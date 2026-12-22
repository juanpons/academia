"""What academia makes in folders that others may use too, the locks that say whose still runs, and
what a start removes (FS-70). Run as test_academia.py is (`python3 -m unittest discover tests`).

Everything is made, and removed, in folders of the tests' own, which the temporary directory, the
scratch folder and every state folder are set to. The cleanup is Linux's: elsewhere its tests are
skipped, and it does nothing."""
import contextlib
import errno
import io
import os
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "src"), str(HERE)]

import apart  # noqa: E402
from apart import set_up as setUpModule, tear_down as tearDownModule  # noqa: E402,F401
from academia import files as places  # noqa: E402
from academia import serve, temporary, tool  # noqa: E402

LINUX = temporary.fcntl is not None and sys.platform == "linux"
N = "0" * 32
DIGEST = "a" * 64


class Own(unittest.TestCase):
    """Folders of the test's own, and nothing used of the host's."""

    def setUp(self):
        dir_ = tempfile.TemporaryDirectory(prefix="academia test ")     # a space, as a path may have
        self.addCleanup(dir_.cleanup)
        self.root = Path(os.path.realpath(dir_.name))
        self.tmp, self.work, self.shared = (self.root / n for n in ("tmp", "work", "shared"))
        for d in (self.tmp, self.work, self.shared):
            d.mkdir()
        for p in (mock.patch.dict(os.environ, {"ACADEMIA_WORK": str(self.work)}),
                  mock.patch.object(tempfile, "tempdir", str(self.tmp)),
                  # None that the host may have.
                  mock.patch.object(places, "WORK", str(self.root / "no-work")),
                  mock.patch.object(tool, "STATE", str(self.root / "no-state"))):
            p.start()
            self.addCleanup(p.stop)
        self.owner = temporary.Owner()
        self.addCleanup(self.let_go, self.owner)

    def let_go(self, owner):
        """The academia has died: what it made, and its locks' files, are left, and no lock is held."""
        for held in owner.held.values():
            held.close()
        owner.held = {}
        owner.ending = owner.ended = True

    def held(self, folder, owner=None):
        """What the academia holds of the folder."""
        at = os.stat(folder)
        return (owner or self.owner).held[at.st_dev, at.st_ino]

    def said(self, f, *args, **kw):
        """(what `f` answers, what it writes to standard error)."""
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            return f(*args, **kw), err.getvalue()

    def inside(self, folder):
        return sorted(p.name for p in Path(folder).iterdir())

    def left(self, folder=None):
        """What an academia that has died left in the folder, as (it, its lock's file, its scratch
        folder, its partial file)."""
        folder, dead = folder or self.shared, temporary.Owner()
        path, _ = dead.folder(dead.take(folder))
        (Path(path) / "hf").mkdir()
        (Path(path) / "hf" / "config.json").write_text("{}")
        part = folder / dead.file_name()
        part.write_bytes(b"cut short")
        self.let_go(dead)
        return dead, folder / temporary.lock_name(dead.id), Path(path), part

    def unremovable(self):
        with self.owner.file(self.shared):
            pass


class Making(Own):
    """What one academia makes, on any system."""

    def test_every_name_holds_the_id_and_is_one_that_a_start_knows(self):
        _, folder = self.owner.folder(self.owner.take(self.shared))
        for pattern, name in ((temporary.FOLDER, folder), (temporary.FILE, self.owner.file_name()),
                              (temporary.LOCK, temporary.lock_name(self.owner.id))):
            self.assertEqual(pattern.fullmatch(name).group(1), self.owner.id)
        self.assertNotEqual(temporary.Owner().id, self.owner.id)

    def test_a_file_becomes_whole_or_is_removed_and_nothing_else_is_left(self):
        with self.owner.file(self.shared) as new:
            new.write(b"whole")
            self.assertEqual(Path(new.path).parent, self.shared)
            new.becomes(self.shared / DIGEST)
        with self.assertRaises(KeyError), self.owner.file(self.shared) as new:
            new.write(b"cut short")
            raise KeyError
        self.assertEqual(self.inside(self.shared), [DIGEST])
        self.assertEqual((self.shared / DIGEST).read_bytes(), b"whole")
        self.assertEqual(self.owner.held, {})

    def test_a_folder_stays_locked_until_the_last_that_needs_it(self):
        with self.owner.file(self.shared):
            with self.owner.file(self.shared):
                self.assertEqual(self.held(self.shared).count, 2)
            self.assertEqual(self.held(self.shared).count, 1)
        self.assertEqual(self.owner.held, {})

    def test_what_cannot_be_removed_keeps_its_folder(self):
        def remove(dir_fd, name, path, problems):
            problems.append((path, "no"))

        with mock.patch.object(temporary, "remove", remove), \
                mock.patch.object(temporary, "remove_path", lambda path: [(path, "no")]):
            _, err = self.said(self.unremovable)
        self.assertIn("could not be removed: no", err)
        held = self.held(self.shared)
        self.assertEqual((held.count, len(held.names)), (0, 1))

    def test_a_folder_of_academias_own_goes_once_it_is_empty_and_no_other_does(self):
        mine, other = self.shared / DIGEST, self.shared / ("b" * 64)
        other.mkdir()
        for folder, make in ((mine, True), (other, False)):
            self.owner.drop(self.owner.take(folder, make))
        self.assertEqual(self.inside(self.shared), [other.name])
        folder = self.owner.take(mine, True)
        (mine / tool.CHECKPOINT).write_bytes(b"checkpoint")
        self.owner.drop(folder)
        self.assertEqual(self.inside(mine), [tool.CHECKPOINT])

    def test_once_it_ends_nothing_more_is_made_and_what_there_is_goes(self):
        place = self.owner.take(self.shared)
        path, _ = self.owner.folder(place)
        (Path(path) / "f").write_text("x")
        (self.shared / DIGEST).write_bytes(b"whole")
        self.owner.end()
        self.assertEqual(self.inside(self.shared), [DIGEST])
        for f in (lambda: self.owner.take(self.shared), lambda: self.owner.folder(place),
                  lambda: self.owner.expect(place, "x"), lambda: self.owner.duplicates([place])):
            with self.assertRaises(OSError):
                f()
        with self.assertRaises(OSError), self.owner.file(self.shared):
            self.fail("a file was made")
        self.assertEqual(self.inside(self.shared), [DIGEST])
        self.owner.gone(place, DIGEST)      # what comes late removes nothing
        self.owner.drop(place)
        self.assertEqual(self.inside(self.shared), [DIGEST])
        self.owner.end()    # and again, as one that ends on its way out may

    def test_once_its_academia_ends_or_its_call_has_closed_no_process_starts(self):
        for end in (lambda keep: self.owner.end(), lambda keep: keep.close()):
            self.owner = temporary.Owner()
            self.addCleanup(self.let_go, self.owner)
            keep = temporary.Keep(self.owner)
            keep.hold(self.shared)
            end(keep)
            with mock.patch.object(subprocess, "Popen", side_effect=AssertionError("a process was started")), \
                    self.assertRaises(OSError) as e:
                temporary.start(["x"], keep)
            self.assertEqual(e.exception.errno, errno.ESHUTDOWN)
            keep.close()

    def test_a_call_closed_twice_lets_go_once(self):
        a, b = temporary.Keep(self.owner), temporary.Keep(self.owner)
        kept, gone = a.scratch([str(self.shared)]), b.scratch([str(self.shared)])
        for _ in range(2):
            b.close()
            self.assertEqual((self.held(self.shared).count, kept.is_dir(), gone.exists()), (1, True, False))
        a.close()
        self.assertEqual((self.owner.held, self.inside(self.shared)), ({}, []))

    def test_a_folder_reached_by_two_paths_is_held_once(self):
        """As one that is bound in two places, whose paths no realpath makes one."""
        other, real_path = str(self.root / "bound"), os.path.realpath
        real_stat, real_open = os.stat, os.open

        def there(path):
            # The second path is the folder itself to the system.
            return str(self.shared) + path[len(other):] if isinstance(path, str) and path.startswith(other) else path

        def opened(path, *args, **kw):
            return real_open(there(path), *args, **kw)
        with mock.patch.object(os.path, "realpath", lambda p, **kw: p if str(p).startswith(other) else real_path(p, **kw)), \
                mock.patch.object(os, "stat", lambda p, **kw: real_stat(there(p), **kw)), \
                mock.patch.object(os, "open", opened):
            began = time.monotonic()
            first, second = self.owner.take(self.shared), self.owner.take(other)
            self.assertLess(time.monotonic() - began, temporary.LOCK_WAIT)
            self.assertIs(first.held, second.held)
            self.assertEqual((first.held.count, len(self.owner.held)), (2, 1))
            # What is made by each is made by its own path, to be renamed beside it.
            self.assertEqual((first.path, second.path), (str(self.shared), other))
            name = self.owner.file_name()
            self.owner.expect(first, name)
            (self.shared / name).write_bytes(b"x")
            if temporary.fcntl:
                self.owner.gone(second, name)       # by the other, and it is the same one
                self.assertFalse((self.shared / name).exists() or first.held.names)
                fds = self.owner.duplicates([first, second])
                self.assertEqual(len(fds), 1)       # one lock, and not one for each path
                temporary.close_all(fds)
            else:
                self.owner.gone(first, name)
            self.owner.drop(first)
            self.assertEqual((second.held.count, len(self.owner.held)), (1, 1))
            self.owner.drop(second)
        self.assertEqual((self.owner.held, self.inside(self.shared)), ({}, []))

    def taking(self, folder):
        """A thread that takes the folder: (it, the number of the error it was raised, once it was)."""
        got = []

        def take():
            try:
                self.owner.take(folder)
                got.append(None)
            except OSError as e:
                got.append(e.errno)
        t = threading.Thread(target=take, daemon=True)
        t.start()
        return t, got

    def test_one_that_waited_for_another_as_the_academia_began_to_end_makes_nothing(self):
        # Another thread has the academia's own lock, as while it locks a folder.
        has, go = threading.Event(), threading.Event()

        def hold():
            with self.owner.lock:
                has.set()
                go.wait(20)
        other = threading.Thread(target=hold, daemon=True)
        other.start()
        self.assertTrue(has.wait(20))
        t, got = self.taking(self.shared / DIGEST)
        t.join(0.2)
        self.assertEqual((t.is_alive(), got), (True, []))       # it waits, and its end is not yet told
        self.owner.ending = True
        go.set()
        t.join(20)
        other.join(20)
        self.assertEqual((got, self.owner.held, self.inside(self.shared)), ([errno.ESHUTDOWN], {}, []))

    def test_a_servers_whole_end_fits_in_five_seconds(self):
        """What it waits for, each at its longest: at an endpoint, and started by its client."""
        # uvicorn looks for its signal ten times a second, and waits a tenth for its connections.
        looks = 0.1 + 0.1
        self.assertLess(looks + temporary.LOCK_WAIT + serve.RUNS_END + serve.REQUESTS_END + serve.REMOVED, 4.5)
        self.assertLess(temporary.LOCK_WAIT + serve.STARTED_RUNS_END + serve.REMOVED, 5)
        self.assertLess(temporary.LOCK_WAIT + temporary.END_WAIT, serve.REMOVED)

    def test_a_server_ends_in_time_though_what_it_made_is_slow_to_remove(self):
        """serve.end() in a process of its own, what it removes being in this test's folder."""
        code = ("import sys, time\n"
                f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
                "from academia import serve, temporary\n"
                "class Runs:\n"
                "    def stop(self, wait): pass\n"
                "def slow(*args):\n"
                "    print('removing', flush=True); time.sleep(600)\n"
                "temporary.clean_in = temporary.remove_path = slow\n"
                "place = temporary.mine.take(sys.argv[1])\n"
                "print(temporary.mine.folder(place)[1], flush=True)\n"
                "serve.end(Runs(), 7)\n")
        p = subprocess.Popen([sys.executable, "-c", code, str(self.shared)], stdout=subprocess.PIPE, text=True)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        name = p.stdout.readline().strip()
        self.assertEqual(p.stdout.readline(), "removing\n")
        began = time.monotonic()
        self.assertEqual(p.wait(20), 7)
        self.assertLess(time.monotonic() - began, serve.REMOVED + 1)
        # What was left is the next start's, its lock's file among it.
        left = [name, *([temporary.lock_name(name.split("-")[1])] if LINUX else [])]
        self.assertEqual(self.inside(self.shared), sorted(left))

    def test_a_server_waits_for_its_runs_once(self):
        academia = serve.Academia(http=True, state=str(self.shared / "state"), device="cpu")
        task, over = serve.Task("train"), threading.Event()
        task.thread = threading.Thread(target=over.wait, args=(20,), daemon=True)
        task.thread.start()
        self.addCleanup(over.set)
        academia.tasks["k"] = task
        began = time.monotonic()
        self.said(academia.stop, 0.4)
        self.assertGreaterEqual(time.monotonic() - began, 0.3)
        # As uvicorn's end is followed by the server's own.
        began = time.monotonic()
        self.said(academia.stop, 10)
        self.assertLess(time.monotonic() - began, 5)

    def test_a_start_looks_in_each_folder_that_scratch_files_may_go_to(self):
        other = self.root / "other"
        other.mkdir()
        none = str(self.root / "none")
        for work, second, state, want in (
                (self.work, other, True, {self.work, other}), (self.work, none, True, {self.work}),
                (none, other, True, {other}), (none, none, True, {self.tmp}),
                (self.work, other, False, {self.work, other, self.tmp}), (none, none, False, {self.tmp})):
            looked = []
            with mock.patch.dict(os.environ, {"ACADEMIA_WORK": str(work)}), \
                    mock.patch.object(places, "WORK", str(second)), \
                    mock.patch.object(temporary, "clean", lambda folder, looked=looked, **kw: looked.append(folder)):
                at = str(self.shared / "state")
                academia = serve.Academia(http=True, device="cpu", state=at if state else None)
                academia.clean_up()
            mine = {at, os.path.join(at, "artifacts")} if state else set()
            self.assertEqual({str(x) for x in looked} - mine, {str(x) for x in want})

    def call(self, **places):
        return tool.Call(artifacts=str(self.shared), out=str(self.shared), **places)

    def test_a_call_leaves_nothing_but_what_is_whole(self):
        for folder in (self.shared / "state", self.shared / DIGEST):
            if folder.name != DIGEST:
                folder.mkdir()
            call, src, watch = self.call(checkpoint=str(folder / tool.CHECKPOINT)), self.root / "src", tool.Watch()
            src.write_bytes(b"checkpoint")
            with call.working(watch) as work:
                self.assertEqual(work.parent, self.work)
                (work / "base").mkdir()
                (folder / call.part).write_bytes(b"cut short, as by a child that was killed")
            self.assertIsNone(watch.keep)
            self.assertEqual((self.inside(self.work), folder.exists()), ([], folder.name != DIGEST))
            with call.working(watch):
                call.write_checkpoint(src)
            self.assertEqual(self.inside(folder), [tool.CHECKPOINT])

    def test_where_its_checkpoints_folder_cannot_be_locked_only_the_writing_of_one_fails(self):
        real, src = temporary.mine.take, self.root / "src"
        src.write_bytes(b"checkpoint")
        (self.shared / "state").mkdir()

        def take(folder, make=False):
            if Path(folder).name == "state":
                raise OSError(errno.EROFS, "Read-only file system")
            return real(folder, make)
        call = self.call(checkpoint=str(self.shared / "state" / tool.CHECKPOINT))
        with mock.patch.object(temporary.mine, "take", take), call.working(tool.Watch()) as work:
            self.assertTrue(work.is_dir())
            # Its child is told, and is the one that would write it.
            with self.assertRaisesRegex(OSError, "Read-only"):
                tool.Call(**call.doc()).write_checkpoint(src)
        self.assertEqual(self.inside(self.shared / "state"), [])


class Left(Own):
    """A call that closes while a process of it runs, on any system: whether one does is replaced."""

    def call(self, runs=True):
        keep = temporary.Keep(self.owner)
        keep.runs = runs
        keep.ended = lambda: not keep.runs
        keep.over = lambda wait=0: not keep.runs
        work = keep.scratch([str(self.shared)])
        self.addCleanup(keep.close_read)
        return keep, work

    def closed(self, keep):
        return self.said(keep.close)[1]

    def test_it_is_cleaned_up_as_a_later_call_starts_or_closes_once_none_runs(self):
        for later in ("starts", "closes"):
            other, _ = self.call(False)
            keep, work = self.call()
            self.assertIn("still runs", self.closed(keep))
            # Not while it runs, whatever starts or closes.
            for _ in range(2):
                self.closed(self.call(False)[0])
                self.assertTrue(work.is_dir())
            keep.runs = False
            if later == "starts":
                new, _ = self.call(False)
                self.assertFalse(work.exists())
                self.closed(new)
            self.closed(other)
            self.assertEqual((self.owner.left, self.owner.held, self.inside(self.shared)), ([], {}, []))
            self.closed(keep)       # and a second close is still nothing

    def test_one_that_ends_is_cleaned_up_and_another_that_runs_is_not(self):
        (a, gone), (b, kept) = self.call(), self.call()
        self.closed(a)
        self.closed(b)
        a.runs = False
        self.owner.look_again()
        self.assertEqual((gone.exists(), kept.is_dir(), self.owner.left), (False, True, [b]))
        self.assertEqual(self.held(self.shared).count, 1)

    def test_of_many_that_look_at_once_one_cleans_it_up_and_the_lock_is_free_meanwhile(self):
        other, _ = self.call(False)     # so that the folder is still held, and a second drop would show
        keep, _ = self.call()
        self.closed(keep)
        real, times, free, go = keep.clean, [], threading.Event(), threading.Event()

        def clean():
            times.append(1)
            free.set()
            go.wait(20)
            real()
        keep.clean, keep.runs = clean, False
        threads = [threading.Thread(target=self.owner.look_again, daemon=True) for _ in range(8)]
        for t in threads:
            t.start()
        self.assertTrue(free.wait(20))
        self.assertTrue(self.owner.lock.acquire(timeout=10))
        self.owner.lock.release()
        go.set()
        for t in threads:
            t.join(20)
        self.assertEqual((len(times), self.held(self.shared).count, self.owner.left), (1, 1, []))
        self.closed(other)

    def test_where_the_academia_ends_as_one_is_cleaned_up_nothing_is_done_twice(self):
        keep, work = self.call()
        self.closed(keep)
        (self.shared / DIGEST).write_bytes(b"whole")
        real, dropped = keep.clean, []

        def clean():
            self.owner.end()        # it comes once the call is off the list, and before anything is removed
            self.assertEqual((self.owner.left, self.owner.held, work.exists()), ([], {}, False))
            # Another has the name since: what comes late removes nothing.
            work.mkdir()
            real()
            dropped.append(keep.read)
        keep.clean, keep.runs = clean, False
        self.owner.look_again()
        self.assertEqual((dropped, work.is_dir()), ([None], True))
        self.assertEqual((self.shared / DIGEST).read_bytes(), b"whole")

    def test_once_the_academia_ends_none_is_looked_at_and_none_is_kept(self):
        keep, work = self.call()
        self.closed(keep)
        keep.clean, keep.runs = mock.Mock(side_effect=AssertionError("it was cleaned up")), False
        self.owner.ending = True
        self.owner.look_again()
        self.assertEqual((self.owner.left, work.is_dir()), ([keep], True))
        late, _ = self.call_that_was_open()
        self.owner.end()
        self.assertEqual((self.owner.left, keep.read), ([], None))
        self.closed(late)
        self.assertEqual((self.owner.left, late.read), ([], None))
        self.owner.look_again()

    def call_that_was_open(self):
        """One that was open before the academia began to end."""
        self.owner.ending = False
        try:
            with mock.patch.object(self.owner, "look_again"):
                return self.call()
        finally:
            self.owner.ending = True


class Beginning(Own):
    """How a server begins (serve.begun), its cleanup replaced: nothing is ever cleaned up here."""

    def setUp(self):
        super().setUp()
        self.did = []

        def clean_up(academia):
            self.did.append("cleaned up")
            temporary.say("a folder could not be removed")
        for p in (mock.patch.object(serve.Academia, "clean_up", clean_up),
                  mock.patch.object(temporary, "mine", self.owner),
                  mock.patch.object(temporary, "messages", temporary.Messages()),
                  mock.patch.dict(os.environ, {temporary.ENV: "3,4"})):
            p.start()
            self.addCleanup(p.stop)

    def test_a_server_cleans_up_before_it_answers_and_holds_nothing_it_was_given(self):
        def serving(academia, *args):
            self.did.append(("answers", os.environ.get(temporary.ENV), academia.http))
            return 5
        sock = mock.Mock()
        for argv, http in (([], False), (["--http", "127.0.0.1:0", "--device", "cpu"], True)):
            self.did.clear()
            self.owner = temporary.Owner()
            os.environ[temporary.ENV] = "3,4"
            with mock.patch.object(serve, "begun", apart.begun), mock.patch.object(serve, "serve_http", serving), \
                    mock.patch.object(serve, "serve_stdio", serving), mock.patch.object(serve.signal, "signal"), \
                    mock.patch.object(serve, "listening", lambda *a: sock), \
                    mock.patch.object(temporary, "mine", self.owner):
                self.assertEqual(self.said(serve.main, argv)[0], 5)
            self.assertEqual(self.did, ["cleaned up", ("answers", None, http)])
            self.assertTrue(self.owner.ended)
            self.assertEqual(self.inside(self.tmp), [])

    def begins(self, f=None, **given):
        """What is written as a server begins, and `f` is called with it."""
        def begin():
            with apart.begun(**given) as academia:
                if f:
                    f(academia)
        return self.said(begin)[1]

    def test_a_start_that_fails_lets_go_of_what_it_made_and_says_what_it_had_to(self):
        def fails(academia):
            self.assertEqual(len(self.inside(self.tmp)), 2 if LINUX else 1)      # its state, and its lock's file
            temporary.say("a folder could not be removed")
            raise KeyError("it cannot start")
        err = io.StringIO()
        with mock.patch.object(serve.Academia, "clean_up", fails), contextlib.redirect_stderr(err), \
                self.assertRaises(KeyError), apart.begun(http=True, device="cpu"):
            self.fail("it answers")
        self.assertEqual(err.getvalue(), "academia: a folder could not be removed\n")
        self.assertEqual((self.inside(self.tmp), self.owner.ended, self.owner.held), ([], True, {}))

    def test_at_an_endpoint_the_device_is_on_the_first_line_and_what_was_to_be_said_comes_after(self):
        def answers(academia):
            temporary.say("a second")
            self.assertEqual(sys.stderr.getvalue(), "")
            serve.serves(academia, "127.0.0.1", 8000)
            temporary.say("a third")
        first, *rest = self.begins(answers, http=True, device="cpu").splitlines()
        self.assertIn("MCP at http://127.0.0.1:8000/mcp, the device cpu, ", first)
        self.assertEqual(rest, ["academia: a folder could not be removed", "academia: a second", "academia: a third"])

    def test_one_that_ends_before_that_line_says_it_all_and_once(self):
        self.assertEqual(self.begins(http=True, device="cpu"), "academia: a folder could not be removed\n")

    def test_a_started_server_says_it_at_once(self):
        def answers(academia):
            self.assertEqual(sys.stderr.getvalue(), "academia: a folder could not be removed\n")
        self.begins(answers)


@unittest.skipUnless(LINUX, "a lock of a file, and what the system says of mounts, are Linux's")
class Locks(Own):
    """Who holds a folder, and until when."""

    def locked(self, path):
        """Whether someone holds the lock of the file."""
        fd = os.open(path, os.O_RDONLY)
        try:
            temporary.fcntl.flock(fd, temporary.fcntl.LOCK_EX | temporary.fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True
        finally:
            os.close(fd)

    def test_a_folder_is_locked_before_anything_is_made_there(self):
        lock = self.shared / temporary.lock_name(self.owner.id)
        with self.owner.file(self.shared):
            self.assertTrue(self.locked(lock))
        self.assertEqual(self.inside(self.shared), [])

    def test_the_locks_file_is_removed_before_it_is_let_go_of_and_never_unlocked(self):
        did, close, unlink, flock = [], os.close, os.unlink, temporary.fcntl.flock
        folder = self.owner.take(self.shared)
        fd = folder.held.fd

        def locks(f, how):
            did.append(how)
            return flock(f, how)
        with mock.patch.object(os, "close", lambda f: (did.append("close") if f == fd else None, close(f))), \
                mock.patch.object(os, "unlink", lambda *a, **k: (did.append("unlink"), unlink(*a, **k))), \
                mock.patch.object(temporary.fcntl, "flock", locks):
            self.owner.drop(folder)
        self.assertEqual(did, ["unlink", "close"])

    def test_a_lock_of_a_file_that_lost_its_name_is_taken_again(self):
        real, times = temporary.fcntl.flock, []
        lock = self.shared / temporary.lock_name(self.owner.id)

        def removed_first(fd, how):
            if not times:
                os.unlink(lock)     # as one that cleans up does, between its opening and its locking
            times.append(fd)
            return real(fd, how)
        with mock.patch.object(temporary.fcntl, "flock", removed_first):
            folder = self.owner.take(self.shared)
        self.assertEqual(len(times), 2)
        self.assertTrue(temporary.same_file(folder.held.fd, lock))
        self.assertTrue(self.locked(lock))

    def test_a_lock_that_one_that_cleans_up_has_is_waited_for_and_not_for_ever(self):
        real, times = temporary.fcntl.flock, []

        def held_once(fd, how):
            times.append(fd)
            if len(times) == 1:
                raise BlockingIOError
            return real(fd, how)
        with mock.patch.object(temporary.fcntl, "flock", held_once):
            self.owner.drop(self.owner.take(self.shared))
        with mock.patch.object(temporary.fcntl, "flock", side_effect=BlockingIOError), \
                mock.patch.object(temporary, "LOCK_WAIT", 0.1), self.assertRaises(OSError) as e:
            self.owner.take(self.shared)
        self.assertEqual((e.exception.errno, self.owner.held), (errno.EAGAIN, {}))

    def test_one_that_tries_for_a_lock_stops_as_the_academia_ends_and_does_not_hold_the_end(self):
        tried = threading.Event()

        def flock(fd, how):
            tried.set()
            raise BlockingIOError
        with mock.patch.object(temporary.fcntl, "flock", flock), mock.patch.object(temporary, "LOCK_WAIT", 20):
            t, got = Making.taking(self, self.shared)
            self.assertTrue(tried.wait(10))
            began = time.monotonic()
            self.owner.end()
            self.assertLess(time.monotonic() - began, 5)
            t.join(10)
        self.assertEqual((got, self.owner.held), ([errno.ESHUTDOWN], {}))

    def test_where_there_can_be_no_lock_nothing_is_made(self):
        with mock.patch.object(temporary.fcntl, "flock", side_effect=OSError(errno.ENOTSUP, "Not supported")):
            with self.assertRaises(OSError), self.owner.file(self.shared):
                self.fail("a file was made with no lock")
            keep = temporary.Keep(self.owner)
            with self.assertRaises(OSError):
                keep.scratch([str(self.shared), str(self.work)])
            keep.close()
        self.assertEqual((self.inside(self.shared), self.inside(self.work), self.owner.held), ([], [], {}))

    def test_a_folder_that_another_removed_empty_is_made_again(self):
        folder, real = self.shared / DIGEST, os.open
        # Before it is opened, and between that and the making of its lock's file.
        for at in (1, 2):
            times = []

            def gone_first(path, *args, at=at, times=times, **kw):
                times.append(path)
                if len(times) == at:
                    os.rmdir(folder)
                return real(path, *args, **kw)
            with mock.patch.object(os, "open", gone_first):
                held = self.owner.take(folder, make=True)
            self.assertEqual(self.inside(folder), [temporary.lock_name(self.owner.id)])
            self.owner.drop(held)
            self.assertFalse(folder.exists())

    def test_the_servers_copies_are_closed_once_a_process_has_started_or_has_not(self):
        keep = temporary.Keep(self.owner)
        keep.hold(self.shared)
        for command, starts in (([sys.executable, "-c", ""], True), (["/no/such/program"], False)):
            before = set(os.listdir("/proc/self/fd"))
            if starts:
                temporary.start(command, keep).wait()
            else:
                with self.assertRaises(OSError):
                    temporary.start(command, keep)
            self.assertEqual(set(os.listdir("/proc/self/fd")), before)
        # So the pipe's end comes at once, and the call's close waits for nothing.
        began = time.monotonic()
        self.assertEqual(self.said(keep.close)[1], "")
        self.assertLess(time.monotonic() - began, temporary.GONE_WAIT / 2)

    def test_where_one_cannot_be_duplicated_the_others_are_closed_and_nothing_starts(self):
        keep, real, made = temporary.Keep(self.owner), os.dup, []
        keep.hold(self.shared)

        def dup(fd):
            if made:
                raise OSError(errno.EMFILE, "Too many open files")
            made.append(real(fd))
            return made[-1]
        with mock.patch.object(os, "dup", dup), \
                mock.patch.object(subprocess, "Popen", side_effect=AssertionError("a process was started")), \
                self.assertRaises(OSError) as e:
            temporary.start(["x"], keep)
        self.assertEqual(e.exception.errno, errno.EMFILE)
        with self.assertRaises(OSError):
            os.fstat(made[0])
        keep.close()

    def test_where_no_descriptor_is_left_to_remove_by_the_lock_stays_and_nothing_is_raised(self):
        with mock.patch.object(os, "dup", side_effect=OSError(errno.EMFILE, "Too many open files")):
            _, err = self.said(self.unremovable)
        self.assertIn("Too many open files", err)
        self.assertEqual((self.held(self.shared).count, len(self.held(self.shared).names)), (0, 1))
        self.assertTrue(self.locked(self.shared / temporary.lock_name(self.owner.id)))

    def test_a_process_that_starts_as_its_academia_ends_holds_its_own_locks(self):
        keep = temporary.Keep(self.owner)
        work = keep.scratch([str(self.shared)])
        lock = self.shared / temporary.lock_name(self.owner.id)
        real, inodes = subprocess.Popen, {os.stat(lock).st_ino, os.fstat(keep.write).st_ino}
        code = ("import os, time\nfrom academia import temporary\n"
                "print(*sorted(os.fstat(f).st_ino for f in temporary.given()), flush=True)\ntime.sleep(600)")
        others = []

        def popen(*args, **kw):
            # Its academia ends once it has its descriptors, and others take the numbers it closed.
            self.said(self.owner.end)
            others.extend(os.open(os.devnull, os.O_RDONLY) for _ in range(8))
            return real(*args, **kw)
        with mock.patch.object(subprocess, "Popen", popen):
            p = self.started(code, keep)
        temporary.close_all(others)
        self.assertEqual(p.stdout.readline().decode().split(), [str(i) for i in sorted(inodes)])
        # Its locks were held throughout, so nothing it may use was removed, and nothing is while it runs.
        self.assertTrue(work.is_dir() and self.locked(lock))
        self.assertTrue(self.said(temporary.clean, str(self.shared))[0])
        self.assertTrue(work.is_dir())
        p.kill()
        p.wait()
        self.assertFalse(self.said(temporary.clean, str(self.shared))[0])
        self.assertEqual(self.inside(self.shared), [])
        self.said(keep.close)

    def started(self, code, keep=None):
        p = temporary.start([sys.executable, "-c", code], keep, {**os.environ, "PYTHONPATH": str(ROOT / "src")},
                            stdout=subprocess.PIPE, start_new_session=True)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        return p

    def test_a_process_that_goes_on_after_its_call_keeps_what_it_may_use(self):
        keep = temporary.Keep(self.owner)
        work = keep.scratch([str(self.shared)])
        p = self.started("import time; print('up', flush=True); time.sleep(600)", keep)
        self.assertEqual(p.stdout.readline(), b"up\n")
        began = time.monotonic()
        with mock.patch.object(temporary, "GONE_WAIT", 0.3):
            _, err = self.said(keep.close)
        self.assertLess(time.monotonic() - began, 5)
        self.assertIn(str(self.shared), err)
        lock = self.shared / temporary.lock_name(self.owner.id)
        self.assertTrue(work.is_dir() and self.locked(lock))
        # Nor does another close, which does not take it for ended.
        self.said(keep.close)
        self.assertTrue(work.is_dir() and self.locked(lock))
        # Nor does its server's own end remove anything, while that process runs.
        self.said(self.owner.end)
        self.assertTrue(work.is_dir() and lock.exists())
        p.kill()
        p.wait()
        self.assertFalse(self.said(temporary.clean, str(self.shared))[0])
        self.assertEqual(self.inside(self.shared), [])

    def test_what_such_a_process_kept_goes_once_it_has_ended_as_a_later_call_starts(self):
        keep = temporary.Keep(self.owner)
        work = keep.scratch([str(self.shared)])
        p = self.started("import time; print('up', flush=True); time.sleep(600)", keep)
        self.assertEqual(p.stdout.readline(), b"up\n")
        with mock.patch.object(temporary, "GONE_WAIT", 0.3):
            self.said(keep.close)
        lock = self.shared / temporary.lock_name(self.owner.id)
        for _ in range(3):
            began = time.monotonic()
            self.said(temporary.Keep(self.owner).close)
            self.assertLess(time.monotonic() - began, 1)    # its process is not waited for
            self.assertTrue(work.is_dir() and self.locked(lock))
        p.kill()
        p.wait()
        before = len(os.listdir("/proc/self/fd"))
        later = temporary.Keep(self.owner)
        self.assertEqual((self.inside(self.shared), self.owner.held, self.owner.left), ([], {}, []))
        later.close()
        # Its pipe, its lock and its folder: none is left open.
        self.assertEqual(before - len(os.listdir("/proc/self/fd")), 3)

    def test_one_that_is_starting_is_one_that_runs(self):
        """Its descriptors are in the server's own hands until it has them."""
        keep = temporary.Keep(self.owner)
        work = keep.scratch([str(self.shared)])
        fds = keep.duplicates()
        with mock.patch.object(temporary, "GONE_WAIT", 0.1):
            self.assertIn("still runs", self.said(keep.close)[1])
        self.owner.look_again()
        self.assertTrue(work.is_dir())
        temporary.close_all(fds)
        self.owner.look_again()
        self.assertEqual(self.inside(self.shared), [])

    def test_one_calls_processes_do_not_hold_back_another(self):
        a, b = temporary.Keep(self.owner), temporary.Keep(self.owner)
        kept, gone = a.scratch([str(self.shared)]), b.scratch([str(self.shared)])
        p = self.started("import time; print('up', flush=True); time.sleep(600)", a)
        self.assertEqual(p.stdout.readline(), b"up\n")
        _, err = self.said(b.close)
        self.assertEqual((err, gone.exists(), kept.exists()), ("", False, True))
        self.assertTrue(self.locked(self.shared / temporary.lock_name(self.owner.id)))
        p.kill()
        p.wait()
        a.close()
        self.assertEqual(self.inside(self.shared), [])

    def test_what_a_process_of_a_call_started_holds_its_folders_too(self):
        """The server and its training process are dead, and one that the latter started is not."""
        third = "import os, time; print('inner', os.getpid(), flush=True); time.sleep(600)"
        second = ("import sys\nfrom academia import temporary\n"
                  f"temporary.start([sys.executable, '-c', {third!r}], start_new_session=True).wait()")
        first = ("import sys\nfrom academia import temporary\n"
                 f"keep = temporary.Keep()\nprint('work', keep.scratch([{str(self.shared)!r}]), flush=True)\n"
                 f"p = temporary.start([sys.executable, '-c', {second!r}], keep, start_new_session=True)\n"
                 "print('training', p.pid, flush=True)\np.wait()")
        server = self.started(first)
        said = dict(server.stdout.readline().decode().strip().split(" ", 1) for _ in range(3))
        work, training, inner = Path(said["work"]), int(said["training"]), int(said["inner"])

        def kill_inner():
            with contextlib.suppress(ProcessLookupError):
                os.kill(inner, signal.SIGKILL)
        self.addCleanup(kill_inner)
        server.kill()
        server.wait()
        os.kill(training, signal.SIGKILL)
        until = time.monotonic() + 10
        while Path(f"/proc/{training}/fd").exists() and self.fds(training) and time.monotonic() < until:
            time.sleep(0.05)
        self.assertTrue(self.said(temporary.clean, str(self.shared))[0])
        self.assertTrue(work.is_dir())
        self.assertEqual(len(self.inside(self.shared)), 2)
        kill_inner()
        while self.said(temporary.clean, str(self.shared))[0] and time.monotonic() < until + 10:
            time.sleep(0.05)
        self.assertEqual(self.inside(self.shared), [])

    def fds(self, pid):
        try:
            return os.listdir(f"/proc/{pid}/fd")
        except OSError:
            return []

    def test_a_run_gives_its_child_what_the_call_holds(self):
        call = tool.Call(checkpoint=str(self.shared / tool.CHECKPOINT))
        code = ("import os, sys\nfrom academia import temporary\n"
                "sys.exit(0 if {os.fstat(f).st_ino for f in temporary.given()} >= set(map(int, sys.argv[1:])) else 9)")
        watch = tool.Watch()
        with mock.patch.dict(os.environ, {"PYTHONPATH": str(ROOT / "src")}), call.working(watch):
            fds = watch.keep.duplicates()
            inodes = [os.fstat(fd).st_ino for fd in fds]
            temporary.close_all(fds)
            self.assertEqual(len(inodes), 3)    # the scratch folder's lock, the checkpoint's, and the pipe
            self.assertEqual(tool.run([sys.executable, "-c", code, *map(str, inodes)], watch), 0)


@unittest.skipUnless(LINUX, "a lock of a file, and what the system says of mounts, are Linux's")
class Cleaning(Own):
    """What a start removes, and above all what it does not."""

    def clean(self, folder=None, **kw):
        return self.said(temporary.clean, str(folder or self.shared), **kw)

    def test_what_an_ended_academia_left_goes_and_nothing_else(self):
        self.left()
        others = {DIGEST: b"artifact", tool.CHECKPOINT: b"checkpoint", "notes.txt": b"a user's",
                  f".{DIGEST}.{N}.part": b"of an academia before ids"}
        for name, data in others.items():
            (self.shared / name).write_bytes(data)
        (self.shared / ("b" * 64)).mkdir()
        (self.shared / ("b" * 64) / tool.CHECKPOINT).write_bytes(b"another")
        (self.shared / "academia-x1y2z3").mkdir()
        self.assertEqual(self.clean(), (False, ""))
        self.assertEqual(self.inside(self.shared), sorted([*others, "b" * 64, "academia-x1y2z3"]))
        self.assertEqual({n: (self.shared / n).read_bytes() for n in others}, others)
        self.assertEqual((self.shared / ("b" * 64) / tool.CHECKPOINT).read_bytes(), b"another")

    def test_nothing_is_removed_of_an_id_with_no_locks_file(self):
        _, lock, work, part = self.left()
        lock.unlink()
        self.left()
        self.clean()
        self.assertEqual(self.inside(self.shared), sorted([work.name, part.name]))
        self.assertEqual((work / "hf" / "config.json").read_text(), "{}")

    def test_nothing_is_removed_of_an_id_whose_lock_is_held(self):
        _, lock, work, part = self.left()
        self.left()
        with open(lock) as f:
            temporary.fcntl.flock(f, temporary.fcntl.LOCK_EX)
            self.assertEqual(self.clean(), (True, ""))
            self.assertEqual(self.inside(self.shared), sorted([lock.name, work.name, part.name]))
        self.assertEqual(self.clean(), (False, ""))
        self.assertEqual(self.inside(self.shared), [])

    def test_nothing_is_removed_where_the_lock_is_of_a_file_that_lost_its_name(self):
        for again in (True, False):
            _, lock, work, part = self.left()
            real = temporary.fcntl.flock

            def replaced(fd, how, lock=lock, again=again):
                # As its owner, or another that cleans up, does between the opening and the locking.
                lock.unlink()
                if again:
                    lock.write_bytes(b"")
                return real(fd, how)
            with mock.patch.object(temporary.fcntl, "flock", replaced):
                self.assertEqual(self.clean(), (False, ""))
            self.assertEqual((work.is_dir(), part.read_bytes(), lock.exists()), (True, b"cut short", again))
            lock.write_bytes(b"")
            self.clean()
            self.assertEqual(self.inside(self.shared), [])

    def test_a_name_that_is_nearly_one_of_academias_is_not(self):
        dead, *_ = self.left()
        i, upper = dead.id, dead.id.upper()
        files = [f"academia-{i}-{N}.part", f".academia-{i}-{N}", f".academia-{i}-{N}.part~", f".academia-{i}-{N[1:]}.part",
                 f".academia-{i}-{N}0.part", f"x.academia-{i}-{N}.part", f".academia-{i}.part", f".academia-{i}-{N}.part\n",
                 f".academia-{i}-{'g' * 32}.part", f"academia-{i}", i, f".academia-{i}.lock.old", f"academia-{i}.lock"]
        if any(c.isalpha() for c in i):
            files += [f".academia-{upper}-{N}.part", f".academia-{upper}.lock"]
        folders = [f"academia-{i}-{N}0", f"academia-{i}-{N[1:]}", f".academia-{i}-{N[:-1]}1", f"my-academia-{i}-{N}"]
        # A name that is exactly one, of the wrong kind.
        folders.append(f".academia-{i}-{N[:-1]}2.part")
        files.append(f"academia-{i}-{N[:-1]}3")
        for name in files:
            (self.shared / name).write_bytes(b"kept")
        for name in folders:
            (self.shared / name).mkdir()
            (self.shared / name / "f").write_bytes(b"kept")
        self.assertEqual(self.clean(), (False, ""))
        self.assertEqual(self.inside(self.shared), sorted(files + folders))
        self.assertTrue(all((self.shared / n / "f").read_bytes() == b"kept" for n in folders))

    def test_no_link_is_followed(self):
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "f").write_bytes(b"kept")
        dead, lock, work, part = self.left()
        # Links within a scratch folder go, and what they lead to does not.
        os.symlink(outside, work / "folder")
        os.symlink(outside / "f", work / "hf" / "file")
        os.link(outside / "f", work / "hard")
        # One with a name of academia's is none of its, whatever it leads to.
        fake = [f"academia-{dead.id}-{N}", f".academia-{dead.id}-{N}.part"]
        os.symlink(outside, self.shared / fake[0])
        os.symlink(outside / "f", self.shared / fake[1])
        self.assertEqual(self.clean(), (False, ""))
        self.assertEqual(self.inside(self.shared), sorted(fake))
        self.assertEqual((self.inside(outside), (outside / "f").read_bytes()), (["f"], b"kept"))
        # Nor is a lock's file that is a link, or a folder, or a FIFO, which would hold the start.
        _, lock, work, part = self.left()
        for make in (lambda: os.symlink(outside / "f", lock), lambda: os.mkfifo(lock), lambda: os.mkdir(lock)):
            lock.unlink()
            make()
            self.assertEqual(self.clean(), (False, ""))
            self.assertTrue(work.is_dir() and part.exists() and os.path.lexists(lock))

    def test_a_folder_put_in_place_of_one_being_removed_is_not_entered_by_a_link(self):
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "f").write_bytes(b"kept")
        _, _, work, _ = self.left()
        real = temporary.open_folder

        def swapped(name, dir_fd=None, follow=False):
            if name == "hf":
                os.rename(work / "hf", self.root / "moved")
                os.symlink(outside, work / "hf")
            return real(name, dir_fd, follow)
        with mock.patch.object(temporary, "open_folder", swapped):
            _, err = self.clean()
        self.assertIn(str(work / "hf"), err)
        self.assertEqual((outside / "f").read_bytes(), b"kept")

    def test_a_mount_point_is_not_entered_and_is_named_by_its_whole_path(self):
        link = self.root / "link"
        os.symlink(self.shared, link)
        for place, through in (("hf", self.shared), ("hf", link), ("", link)):
            _, lock, work, part = self.left()
            (work / "other").write_bytes(b"x")
            at, real = (work / place).resolve(), temporary.mount_of

            def mount(fd, at=at, real=real):
                # As the system says of a folder bound there, which is on the same device.
                return -1 if os.readlink(f"/proc/self/fd/{fd}") == str(at) else real(fd)
            with mock.patch.object(temporary, "mount_of", mount):
                got, err = self.clean(through)
            self.assertFalse(got)
            # By where it really is, with its space, and not by the link.
            self.assertIn(f"{at} could not be removed: it is a mount point", err)
            self.assertEqual((work / "hf" / "config.json").read_text(), "{}")
            self.assertTrue(lock.exists())
            # All else that could be is removed.
            self.assertEqual(((work / "other").exists(), part.exists()), (place == "", False))
            self.assertEqual(self.clean(), (False, ""))
            self.assertEqual(self.inside(self.shared), [])

    def test_where_mounts_cannot_be_told_no_folder_is_removed(self):
        _, lock, work, _ = self.left()
        real = open

        def opened(path, *args, **kw):
            if str(path).startswith("/proc/self/fdinfo/"):
                raise FileNotFoundError(errno.ENOENT, "No such file or directory", path)
            return real(path, *args, **kw)
        with mock.patch("builtins.open", opened):
            _, err = self.clean()
        self.assertIn(str(work), err)
        self.assertTrue(lock.exists())
        self.assertEqual((work / "hf" / "config.json").read_text(), "{}")

    def test_what_cannot_be_removed_is_named_once_and_tried_again_by_the_next(self):
        _, lock, work, _ = self.left()
        for n in range(40):
            (work / f"f{n}").write_bytes(b"x")
        real = os.unlink

        def unlink(name, *args, **kw):
            if str(name).startswith("f"):
                raise PermissionError(errno.EACCES, "Permission denied")
            return real(name, *args, **kw)
        with mock.patch.object(os, "unlink", unlink):
            _, err = self.clean()
        self.assertEqual(sorted(err.splitlines()), sorted(
            f"academia: {work / f'f{n}'} could not be removed: Permission denied" for n in range(40)))
        self.assertTrue(lock.exists() and work.is_dir())
        self.assertEqual(self.clean(), (False, ""))
        self.assertEqual(self.inside(self.shared), [])

    def test_one_that_cannot_be_cleaned_up_keeps_no_other_and_not_the_start(self):
        a, b = self.left(), self.left()
        real = temporary.clean_one

        def one(dir_fd, path, of):
            if of == a[0].id:
                raise RuntimeError("a fault")
            return real(dir_fd, path, of)
        with mock.patch.object(temporary, "clean_one", one):
            got, err = self.clean()
        self.assertEqual((got, a[2].is_dir(), b[2].exists()), (False, True, False))
        self.assertIn(a[1].name, err)
        for folder in (self.root / "none", self.shared / DIGEST):
            (self.shared / DIGEST).write_bytes(b"a file")
            self.assertEqual(self.clean(folder), (False, ""))

    def test_a_locks_file_is_opened_to_be_written_and_to_be_read_only_where_it_may_not_be(self):
        real, how = os.open, os.O_RDWR | os.O_WRONLY | os.O_CREAT
        for code, want in ((None, [os.O_RDWR]), *((c, [os.O_RDWR, os.O_RDONLY]) for c in (
                errno.EACCES, errno.EPERM, errno.EROFS)), (errno.EMFILE, [os.O_RDWR])):
            _, lock, work, _ = self.left()
            asked = []

            def opened(name, flags, *args, code=code, lock=lock, asked=asked, **kw):
                if name == lock.name:
                    self.assertEqual(flags & (os.O_NOFOLLOW | os.O_NONBLOCK), os.O_NOFOLLOW | os.O_NONBLOCK)
                    asked.append(flags & how)
                    if code and flags & os.O_RDWR:
                        raise OSError(code, "not so")
                return real(name, flags, *args, **kw)
            with mock.patch.object(os, "open", opened):
                _, err = self.clean()
            self.assertEqual(asked, want)
            self.assertEqual((work.exists(), lock.name in err), (code == errno.EMFILE,) * 2)

    def test_only_one_id_is_cleaned_up_where_it_is_asked(self):
        a, b = self.left(), self.left()
        self.clean(only=a[0].id)
        self.assertEqual(self.inside(self.shared), sorted(p.name for p in b[1:]))

    # --- the folders a server looks in

    def academia(self, **kw):
        """A server, as main() makes one, with an id of its own."""
        owner = temporary.Owner()
        self.addCleanup(self.let_go, owner)
        with mock.patch.object(temporary, "mine", owner):
            return serve.Academia(http=True, device="cpu", **kw), owner

    def places(self):
        state, files = self.root / "state", self.root / "files"
        key = state / DIGEST
        for d in (state / "artifacts", key, files / "out"):
            d.mkdir(parents=True)
        return state, files, key

    def test_a_start_looks_in_each_folder_the_server_uses(self):
        state, files, key = self.places()
        whole = {state / "artifacts" / DIGEST: b"a", key / tool.CHECKPOINT: b"c", files / "out" / DIGEST: b"o",
                 files / "mine.jsonl": b"u", state / tool.CHECKPOINT: b"s"}
        for path, data in whole.items():
            path.write_bytes(data)
        folders = (state, state / "artifacts", key, files / "out", self.work)
        left = [x for folder in folders for x in self.left(folder)[1:]]
        # Neither the folder of files itself, nor the temporary directory of one with --state, is its.
        kept = [x for folder in (files, self.tmp, self.shared) for x in self.left(folder)[1:]]
        academia, _ = self.academia(state=str(state), files=str(files))
        _, err = self.said(academia.clean_up)
        self.assertEqual((err, [p for p in left if p.exists()], [p for p in kept if not p.exists()]), ("", [], []))
        self.assertEqual({p: p.read_bytes() for p in whole}, whole)

    def test_a_users_own_files_beside_what_goes_are_kept(self):
        _, files, _ = self.places()
        out, mine = files / "out", {}
        # With no --state, so that the temporary directory is looked in too.
        academia, _ = self.academia(files=str(files))
        for folder in (out, self.tmp, self.work):
            dead, *left = self.left(folder)
            (folder / "academia").mkdir()
            kept = [folder / name for name in (
                "notes.txt", ".hidden", "academia.json", "academia-notes", f"{DIGEST}.bak",
                f"copy of {dead.file_name()}", f"academia/{dead.file_name()}")]
            for path in kept:
                path.write_bytes(b"a user's")
            mine[folder] = (left, kept)
        self.assertEqual(self.said(academia.clean_up)[1], "")
        for folder, (left, kept) in mine.items():
            self.assertEqual([p for p in left if p.exists()], [], folder)
            self.assertEqual([p.read_bytes() for p in kept], [b"a user's"] * len(kept))
        self.assertTrue(academia.state.is_dir())

    def test_only_a_real_folder_with_a_keys_whole_name_is_a_checkpoints(self):
        state, files, key = self.places()
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        os.symlink(elsewhere, state / ("c" * 64))
        others = [elsewhere]
        for name in ("d" * 63, "d" * 65, "D" * 64, "kept"):
            (state / name).mkdir()
            others.append(state / name)
        kept = [x for folder in others for x in self.left(folder)[1:]]
        academia, _ = self.academia(state=str(state))
        self.said(academia.clean_up)
        self.assertEqual([p for p in kept if not p.exists()], [])

    def test_the_temporary_state_of_one_with_no_state_goes_whole_once_it_has_ended(self):
        first, dead = self.academia()
        (first.artifacts() / DIGEST).write_bytes(b"whole")
        self.assertEqual(first.state.parent, self.tmp)
        self.assertEqual(stat.S_IMODE(first.state.stat().st_mode), 0o700)
        second, owner = self.academia()
        self.said(second.clean_up)
        self.assertTrue((first.artifacts() / DIGEST).exists())
        self.let_go(dead)
        self.said(second.clean_up)
        self.assertFalse(first.state.exists())
        self.assertTrue(second.state.is_dir())
        # A process of its call holds it as its server does.
        call = second.call_of("train", {"model": None, "examples": []})
        self.assertEqual(call.within, str(self.tmp))
        with mock.patch.object(temporary, "mine", owner):
            watch = tool.Watch()
            with call.working(watch):
                self.assertIn(self.held(self.tmp, owner), [p.held for p in watch.keep.places])
        self.said(owner.end)
        self.assertEqual(self.inside(self.tmp), [])

    def test_a_started_servers_out_is_never_looked_in(self):
        looked = []
        with mock.patch.object(temporary, "clean", lambda folder, **kw: looked.append(str(folder))), \
                mock.patch.object(tool, "STATE", str(self.shared)):
            serve.Academia().clean_up()
        self.assertIn(str(self.shared), looked)
        self.assertNotIn(tool.OUT, looked)
        self.assertEqual(set(looked), {str(self.shared), str(self.work), str(self.tmp)})


if __name__ == "__main__":
    unittest.main()
