"""The temporary files and folders academia makes in folders that others may use too, and the locks
that say whose still runs (FUNCTIONAL-SPECS.md, FS-70).

- **An id.** Each server, and each `academia pack`, has one, drawn at random as it starts: `mine`
  holds it. It is in the name of all it makes: `.academia-<id>-<n>.part`, a file, and
  `academia-<id>-<n>`, a folder, all within which goes with it. No other name is academia's.
- **A lock.** Before it makes any in a folder, it locks (`flock`) the file `.academia-<id>.lock`
  there. Where that cannot be done, it makes none there, and what needed one fails as if its own
  write had (OSError). The lock is of the open file, so every process that has it open holds it:
  each one started for a call is given it (`Keep`, `start`), and gives it to those it starts.
- **Letting go.** Once a folder holds nothing temporary of its own, and no process can make any
  there, it removes the lock's file and only then closes it. It never unlocks it (`LOCK_UN`),
  which would unlock it for every process that holds it.
- **A lock counts only on the file that still has its name.** Between opening and locking a file,
  another may have removed it. So whoever has a lock looks whether the name is still that file.
- **The cleanup** (`clean`), as a server starts: of each id whose lock it can take, what has
  exactly one of the names above, and then the lock's file. Everything is opened and removed by
  its name in a folder held open, with no link followed and no mount point entered.

A lock is Linux's, as a container is: elsewhere, where academia's own tests run too, nothing is
locked, and nothing is cleaned up."""
import contextlib
import errno
import os
import re
import select
import shutil
import stat
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None

LOCK = re.compile(r"\.academia-([0-9a-f]{32})\.lock")
FILE = re.compile(r"\.academia-([0-9a-f]{32})-[0-9a-f]{32}\.part")
FOLDER = re.compile(r"academia-([0-9a-f]{32})-[0-9a-f]{32}")
# The descriptors a process started for a call was given to hold, for those it starts itself.
ENV = "ACADEMIA_HELD"
# How long a lock is tried for. Only one that cleans up could have that of a new file, for as long
# as it takes to find nothing to remove. Other requests may wait for it.
LOCK_WAIT = 0.2
# How long the processes of a call that has ended are waited for. Where one goes on, its locks are
# held and nothing is removed, and the call is answered.
GONE_WAIT = 2.0
# How long a server that ends waits for its locks, which a process that has just been killed may
# still hold.
END_WAIT = 0.5


class Messages:
    """What academia writes to standard error of its own, a line each. Between hold() and release(),
    which writes them, they wait: at an endpoint the first line is the server's (FS-62)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.waiting = None

    def hold(self):
        with self.lock:
            self.waiting = []

    def say(self, text):
        with self.lock:
            if self.waiting is None:
                print(text, file=sys.stderr, flush=True)
            else:
                self.waiting.append(text)

    def release(self, first=None):
        """Writes `first`, where there is one, and then what waits. Nothing waits from here on."""
        with self.lock:
            waiting, self.waiting = self.waiting or [], None
            for text in ([first] if first else []) + waiting:
                print(text, file=sys.stderr, flush=True)


messages = Messages()


def say(text):
    messages.say(f"academia: {text}")


def lock_name(of):
    return f".academia-{of}.lock"


def same_file(fd, name, dir_fd=None):
    """Whether `name` is, now, the file open as `fd`."""
    try:
        there = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return os.path.samestat(there, os.fstat(fd))


# --- what one academia holds


class Held:
    """A folder this academia has locked. It is one folder by what it is, its device and inode
    (`key`), and not by its path: two paths may lead to it, as where it is bound in two places. It
    is held open too (`dir`), so that no other is given its inode meanwhile. `fd` is the lock's
    descriptor, `make` whether the folder is academia's own to make, and so to remove once it is
    empty, `count` how many need it, and `names` what it made there that is not known to be gone.
    Where nothing is locked, `dir` and `fd` are None."""

    def __init__(self, key, path, dir_fd, fd, make):
        self.key, self.path, self.dir, self.fd, self.make = key, path, dir_fd, fd, make
        self.count, self.names = 0, set()

    def close(self):
        fds, self.fd, self.dir = (self.fd, self.dir), None, None
        close_all(fd for fd in fds if fd is not None)


class Place:
    """One need of a folder, which take() answers and drop() ends: what is held, and the path it was
    asked for by. What is made there is made by that path, so that it can be renamed to a name
    beside it: between two places one folder is bound in, nothing can be."""

    def __init__(self, held, path):
        self.held, self.path = held, path


class New:
    """A temporary file, open to be written. `look`, where there is one, is called before each write
    and just before it gets its name: what that raises, as where a run was cancelled, ends it."""

    def __init__(self, path, file, look=None):
        self.path, self.file, self.look = path, file, look or (lambda: None)

    def write(self, data):
        self.look()
        return self.file.write(data)

    def tell(self):     # which tarfile asks, as it writes to one
        return self.file.tell()

    def becomes(self, dest):
        """The file whole: it gets the name `dest`, in place of what has it."""
        self.file.close()
        self.look()
        os.replace(self.path, dest)


class Owner:
    """One academia, by its id: what it locks, and what it makes there."""

    def __init__(self):
        self.id = uuid.uuid4().hex
        self.held = {}
        # The calls that have closed while a process of theirs still ran (Keep.close). Whoever takes
        # one off this list, with the lock, is the only one to see to it.
        self.left = []
        # Set first as the academia ends, with no lock, so that no one waits for a folder's lock
        # then; and, once what it held is let go of, `ended`. Nothing is made from the first on.
        self.ending = self.ended = False
        # Of what is above. It is held while a folder is locked (LOCK_WAIT at most), and as the
        # academia ends.
        self.lock = threading.RLock()

    def file_name(self):
        return f".academia-{self.id}-{uuid.uuid4().hex}.part"

    def going_on(self):
        """Raises OSError once this academia ends."""
        if self.ending:
            raise OSError(errno.ESHUTDOWN, "this academia is ending")

    def take(self, folder, make=False):
        """One more needs the folder, which is locked before this returns: its Place. With `make`,
        for a folder that is academia's own, it is made where it is not there, and removed once no
        one needs it where it is empty. Raises OSError where it cannot be locked."""
        path = os.path.realpath(folder)
        until = time.monotonic() + LOCK_WAIT
        while True:
            with self.lock:
                self.going_on()
                if make:
                    os.makedirs(path, exist_ok=True)
                try:
                    held = self._held(path, make, until)
                except FileNotFoundError:
                    # Another that shares it may have removed the folder, empty, since it was made.
                    if not make or time.monotonic() > until:
                        raise
                    continue
                held.count += 1
                return Place(held, path)

    def _held(self, path, make, until):
        """What is held of the folder that `path` leads to now, locked where it was not."""
        if not fcntl:
            at = os.stat(path)
            key = (at.st_dev, at.st_ino)
            if key not in self.held:
                self.held[key] = Held(key, path, None, None, make)
            return self.held[key]
        dir_fd = open_folder(path, follow=True)
        try:
            at = os.fstat(dir_fd)
            key = (at.st_dev, at.st_ino)
            if key not in self.held:
                self.held[key] = Held(key, path, dir_fd, self._locked(dir_fd, path, until), make)
                dir_fd = None
            return self.held[key]
        finally:
            if dir_fd is not None:
                os.close(dir_fd)

    def _locked(self, dir_fd, path, until):
        """The lock's file of the open folder, made and locked: its descriptor."""
        name = lock_name(self.id)
        while True:
            self.going_on()
            fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o644,
                         dir_fd=dir_fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if same_file(fd, name, dir_fd):
                    return fd
            except BlockingIOError:
                pass    # one that cleans up has it, and removes it
            except BaseException:
                # It cannot be locked here: nothing is made, and it stands for nothing.
                with contextlib.suppress(OSError):
                    os.unlink(name, dir_fd=dir_fd)
                os.close(fd)
                raise
            os.close(fd)
            if time.monotonic() > until:
                raise OSError(errno.EAGAIN, f"its lock could not be taken within {LOCK_WAIT} s",
                              os.path.join(path, name))
            time.sleep(0.01)

    def drop(self, place):
        """One fewer needs the folder. After the last, its lock's file is removed and then let go of,
        unless something this academia made is still there."""
        held = place.held
        with self.lock:
            if self.ended:
                return
            held.count -= 1
            if held.count or held.names:
                return
            if held.fd is not None:
                name = lock_name(self.id)
                try:
                    if same_file(held.fd, name, held.dir):
                        os.unlink(name, dir_fd=held.dir)
                except OSError as e:
                    # Kept locked, as its file is: the next one that needs the folder has it so.
                    say(f"the lock {os.path.join(place.path, name)} could not be removed: {e.strerror or e}")
                    return
            held.close()
            del self.held[held.key]
            if held.make:
                with contextlib.suppress(OSError):
                    os.rmdir(held.path)

    def expect(self, place, name):
        """Something of this name may be made in the folder."""
        with self.lock:
            self.going_on()
            place.held.names.add(name)

    def gone(self, place, name):
        """Removes what has this name in the folder, where it is there. What cannot be removed is
        named, and keeps the folder locked. Once this academia has ended, end() has seen to it."""
        held, path, problems = place.held, os.path.join(place.path, name), []
        try:
            with self.lock:
                if self.ended:
                    return
                # Its own, since the folder's may be closed, and its number another's, meanwhile.
                dir_fd = os.dup(held.dir) if fcntl else None
            if fcntl:
                try:
                    remove(dir_fd, name, path, problems)
                finally:
                    os.close(dir_fd)
            else:
                problems = remove_path(path)
        except OSError as e:    # no descriptor is left: what the call made of its work still stands
            problems.append((path, e.strerror or str(e)))
        if not problems:
            with self.lock:
                held.names.discard(name)
        tell(problems)

    @contextlib.contextmanager
    def file(self, folder, look=None):
        """A new file in the folder, as a `New`, removed at the end where it was given no other name.
        It is made here, and never made again by its name: none is made once this academia ends."""
        place, name = self.take(folder), self.file_name()
        try:
            path = os.path.join(place.path, name)
            with self.lock:
                self.going_on()
                place.held.names.add(name)
                try:
                    file = open(path, "xb")
                except BaseException:
                    place.held.names.discard(name)
                    raise
            try:
                with file:
                    yield New(path, file, look)
            finally:
                self.gone(place, name)
        finally:
            self.drop(place)

    def folder(self, place):
        """A new folder in the place: (its path, its name). Only this user may look into it."""
        name = f"academia-{self.id}-{uuid.uuid4().hex}"
        path = os.path.join(place.path, name)
        with self.lock:
            self.going_on()
            os.mkdir(path, 0o700)
            place.held.names.add(name)
        return path, name

    def duplicates(self, places, more=()):
        """Duplicates of the locks of these places, and of the descriptors `more`, for a process that
        starts. A duplicate holds the same lock. They are the caller's to close, and no one closes
        them before. Raises OSError once this academia ends, so that no process starts without."""
        out = []
        with self.lock:
            self.going_on()
            try:
                for fd in (*sorted({p.held.fd for p in places if p.held.fd is not None}), *more):
                    out.append(os.dup(fd))
            except BaseException:
                close_all(out)
                raise
        return out

    def leave(self, keep):
        """Keeps a call that has closed, a process of which still runs, to be looked at again. False
        once this academia has ended: what a process may use is then left for a later start."""
        with self.lock:
            if self.ended:
                return False
            self.left.append(keep)
            return True

    def look_again(self):
        """Cleans up each call that was left whose processes have all ended since. It waits for none.
        Once this academia ends, end() sees to them all."""
        with self.lock:
            if self.ending:
                return
            over = [keep for keep in self.left if keep.over()]
            self.left = [keep for keep in self.left if keep not in over]
        # With no lock held, since removing a folder may be slow. Where end() comes meanwhile, it
        # has let go of everything, and gone() and drop() do nothing.
        for keep in over:
            keep.clean()

    def end(self):
        """This academia ends, and makes nothing from here on: it lets go of every lock and then
        removes what it made, as another that starts would. Where a process it started still runs,
        that one holds the lock, and nothing there is removed."""
        self.ending = True
        with self.lock:
            if self.ended:
                return
            self.ended = True
            held, self.held = list(self.held.values()), {}
            left, self.left = self.left, []
            for keep in left:
                keep.close_read()
            for h in held:
                if h.fd is not None:
                    os.close(h.fd)
                    h.fd = None
            until = time.monotonic() + END_WAIT
            for h in held:
                if h.dir is None:
                    for name in h.names:
                        remove_path(os.path.join(h.path, name))
                else:
                    while clean_in(h.dir, h.path, self.id) and time.monotonic() < until:
                        time.sleep(0.02)
                h.close()
                if h.make:
                    with contextlib.suppress(OSError):
                        os.rmdir(h.path)


mine = Owner()


# --- what one call holds


def close_all(fds):
    for fd in fds:
        os.close(fd)


class Keep:
    """What a call holds while it or a process started for it runs: the locks of the folders it
    needs, and a pipe whose other end each such process has, so that its end of file shows that
    every one has ended, also one that outlived the one that started it."""

    def __init__(self, owner=None):
        self.owner = owner or mine
        self.owner.look_again()
        self.places, self.made, self.closed = [], [], False
        self.read = self.write = None
        if fcntl:
            self.read, self.write = os.pipe()

    def hold(self, folder, make=False):
        """The folder's Place, locked as long as the call needs it. Raises OSError where it cannot
        be."""
        place = self.owner.take(folder, make)
        self.places.append(place)
        return place

    def file(self, place):
        """A name in the place for a file that a process of the call may make there."""
        name = self.owner.file_name()
        self.owner.expect(place, name)
        self.made.append((place, name))
        return name

    def scratch(self, bases):
        """A new folder in the first of `bases` where one can be made. Raises OSError where there is
        none, saying why for each."""
        whys, code = [], None
        for base in bases:
            try:
                place = self.hold(base)
                path, name = self.owner.folder(place)
            except OSError as e:
                whys.append(f"{base}: {e.strerror or e}")
                code = e.errno
                continue
            self.made.append((place, name))
            return Path(path)
        raise OSError(code, "no scratch folder can be made in " + "; nor in ".join(whys))

    def duplicates(self):
        """What a process of the call that starts now is given to hold, for the caller to close once
        it has started. Raises OSError once its academia ends, or the call has closed."""
        if self.closed:
            raise OSError(errno.ESHUTDOWN, "the call has ended")
        if not fcntl:
            self.owner.going_on()
            return []
        return self.owner.duplicates(self.places, [self.write])

    def ended(self):
        """Whether every process of the call has ended, within GONE_WAIT."""
        if self.write is None:
            return True
        write, self.write = self.write, None
        os.close(write)
        return self.over(GONE_WAIT)

    def over(self, wait=0):
        """Whether the pipe is at its end of file, within `wait` seconds. Only a call that has closed
        is asked: it starts no process, so from then on none has the other end."""
        look = select.poll()
        look.register(self.read, 0)     # the end of file alone
        return bool(look.poll(wait * 1000))

    def close(self):
        """The call needs nothing more, and starts no process: once none of its own is left, what it
        made is removed, and then its locks are let go of. Where one is left, all is kept as it is,
        and the locks held, and it is looked at again as a later call starts or closes
        (Owner.look_again), until this academia ends. A second time does nothing: least of all
        does it take a process that was left for one that has ended."""
        if self.closed:
            return
        self.closed = True
        if self.ended():
            self.clean()
        else:
            if not self.owner.leave(self):
                self.close_read()
            say(f"a process of a call that has ended still runs after {GONE_WAIT} s: what it may use is kept "
                f"while it does, in {', '.join(sorted({p.path for p in self.places}))}")
        self.owner.look_again()

    def clean(self):
        """No process of the call is left: what it made is removed, and its locks are let go of. It is
        called once: by close(), or by whoever took it off the list of those left."""
        try:
            for place, name in self.made:
                self.owner.gone(place, name)
            for place in reversed(self.places):
                self.owner.drop(place)
        finally:
            self.close_read()

    def close_read(self):
        if self.read is not None:
            read, self.read = self.read, None
            os.close(read)


def given():
    """The descriptors this process was given to hold, and so gives to those it starts."""
    out = []
    for text in os.environ.get(ENV, "").split(","):
        if text.isdigit():
            with contextlib.suppress(OSError):
                os.fstat(int(text))
                out.append(int(text))
    return out


def start(command, keep=None, env=None, **options):
    """The process `command`, started as subprocess.Popen starts one, holding what `keep` does or,
    with none, what this process was itself given. Python closes every other descriptor as it
    starts one. Raises OSError where `keep`'s academia ends, and starts nothing."""
    own = keep.duplicates() if keep else []
    try:
        fds = own if keep else given()
        env = dict(os.environ if env is None else env)
        env[ENV] = ",".join(map(str, fds))
        return subprocess.Popen(command, env=env, pass_fds=tuple(fds), **options)
    finally:
        close_all(own)


# --- removing


def tell(problems):
    """Names each thing that could not be removed, and why."""
    for path, why in problems:
        say(f"{path} could not be removed: {why}")


def mount_of(fd):
    """The number of the mount that the open file is on. It tells a folder that is a mount point
    from its place, also where both are on one device, as a folder bound there is."""
    try:
        with open(f"/proc/self/fdinfo/{fd}", encoding="ascii") as f:
            for line in f:
                if line.startswith("mnt_id:"):
                    return int(line.split(":")[1])
    except (OSError, ValueError) as e:
        # Never as it is: a file that is not there would be taken for what was to be removed.
        raise OSError(errno.ENOTSUP, f"the system does not say what mount it is on: {e}") from e
    raise OSError(errno.ENOTSUP, "the system does not say what mount it is on")


def open_folder(name, dir_fd=None, follow=False):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | (0 if follow else os.O_NOFOLLOW)
    return os.open(name, flags, dir_fd=dir_fd)


def remove(dir_fd, name, path, problems):
    """Removes `name` of the open folder, with all in it where it is a folder: whether it is gone. No
    link is followed, and nothing removed in a folder that is not on the mount of the one it is in.
    What cannot be removed is added to `problems`, as (its path, why), `path` being that of `name`."""
    try:
        if not stat.S_ISDIR(os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode):
            os.unlink(name, dir_fd=dir_fd)
            return True
        fd = open_folder(name, dir_fd)
        try:
            if mount_of(fd) != mount_of(dir_fd):
                problems.append((path, "it is a mount point"))
                return False
            gone = [remove(fd, n, os.path.join(path, n), problems) for n in os.listdir(fd)]
        finally:
            os.close(fd)
        if all(gone):
            os.rmdir(name, dir_fd=dir_fd)
        return all(gone)
    except FileNotFoundError:
        return True
    except (OSError, RecursionError) as e:
        problems.append((path, getattr(e, "strerror", None) or str(e)))
        return False


def remove_path(path):
    """Removes what is at `path`, where nothing is locked: what could not be, as remove() has it."""
    if os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)
    else:
        with contextlib.suppress(OSError):
            os.unlink(path)
    return [(path, "it is still there")] if os.path.lexists(path) else []


# --- what ended academias left


def is_made(dir_fd, name, of):
    """Whether `name` of the open folder is a temporary file or folder that the academia `of` made
    there: exactly such a name, and what it is the name of. A link is neither."""
    for pattern, is_one in ((FILE, stat.S_ISREG), (FOLDER, stat.S_ISDIR)):
        m = pattern.fullmatch(name)
        if m and m.group(1) == of:
            try:
                return is_one(os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode)
            except FileNotFoundError:
                return False
    return False


def clean(folder, only=None, follow=True):
    """Removes, of each academia that has ended, or of the one whose id is `only`, what it made in the
    folder itself, and then its lock's file there. Whether one is left, whose lock is held. A
    folder that is not there holds nothing. Nothing is raised: what cannot be removed is named,
    with why, and its lock's file stays, so that a later start tries again. Without `follow`, a
    folder that is a link is left alone."""
    if not fcntl:
        return False
    try:
        fd = open_folder(folder, follow=follow)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as e:
        if follow or e.errno != errno.ELOOP:
            say(f"{folder} could not be looked in for what others left: {e.strerror or e}")
        return False
    try:
        return clean_in(fd, folder, only)
    finally:
        os.close(fd)


def clean_in(fd, folder, only=None):
    """What clean() does, in the open folder."""
    left = False
    try:
        # Where it really is: what cannot be removed is named by that.
        path = os.readlink(f"/proc/self/fd/{fd}")
        for name in os.listdir(fd):
            m = LOCK.fullmatch(name)
            if m and only in (None, m.group(1)):
                try:
                    left = clean_one(fd, path, m.group(1)) or left
                except Exception as e:  # noqa: BLE001 - the server starts, whatever was left
                    say(f"{os.path.join(path, name)}: what its academia left could not be removed: {e}")
    except OSError as e:
        say(f"{folder} could not be looked in for what others left: {e.strerror or e}")
    return left


def open_lock(name, dir_fd):
    """A lock's file that is there, open to be locked; it is never made. To be written to, since some
    filesystems lock only such a file for one alone; where that is not allowed, to be read."""
    flags = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        return os.open(name, os.O_RDWR | flags, dir_fd=dir_fd)
    except OSError as e:
        if e.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise
        return os.open(name, os.O_RDONLY | flags, dir_fd=dir_fd)


def clean_one(dir_fd, path, of):
    """What clean() does for the academia `of`, in the open folder: whether its lock is held."""
    name = lock_name(of)
    try:
        fd = open_lock(name, dir_fd)
    except OSError as e:
        # Gone meanwhile; or a link, a folder or a socket, which is none.
        if e.errno in (errno.ENOENT, errno.ELOOP, errno.EISDIR, errno.ENXIO):
            return False
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        # The lock is of the file that was opened: it says nothing unless that has the name still.
        if not same_file(fd, name, dir_fd):
            return False
        # Looked for only now: until its lock was taken, that academia might have made more.
        problems = []
        for found in os.listdir(dir_fd):
            if is_made(dir_fd, found, of):
                remove(dir_fd, found, os.path.join(path, found), problems)
        if not problems:
            os.unlink(name, dir_fd=dir_fd)
        tell(problems)
        return False
    finally:
        os.close(fd)
