"""Containers of the image under test, run with `ctr` by the test's own user.

- **From the unpacked image** (support/images.py), its root read-only and shared by every
  container. Each has a `/tmp` of its own, a folder of the host's, unless it is given another.
  The image's own `/work` is therefore not writable, unless a scenario mounts one.
- **As root in the container**, with the image's environment. What it writes to a folder bound
  in is root's on the host, so `own(...)` hands such folders back before they are removed.
- **With a runtime spec of its own.** `ctr run`'s options leave a container in the host's cgroup
  namespace, where `/sys/fs/cgroup` is the machine's and shows no limit of its own (tried on
  drome-ci-2, 2026-11-29). So `ctr container create` makes the spec from the options, the
  container is removed, the spec is given a cgroup namespace, and `ctr run --config` runs it.
- **Standard input** reaches the container, and its end too, once the container has started: an
  input closed before that is never seen to end (tried the same day). A caller closes it after
  the first answer.
- **What runs in a container** is read from the host's `/proc`: its first process and all its
  descendants, since what loses its parent in a container becomes its first process's child.
- **Its processes are root's**, so the test's user cannot signal them. `kill` has containerd kill
  the first, and the kernel then kills the others; `kill_only` kills some of them, by the numbers
  they have inside, with a command run in the container (`inside`).
- **What its limit did** is read from the host's `/sys/fs/cgroup`, in its own cgroup. `swap=False`
  gives it none: without it, a container at its memory limit would swap, and not be killed.
"""
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

from support.cleanup import all_of, every, note, quietly
from support.images import Missing, ctr, image, namespace

PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
RUN_WAIT = 300
STOP_WAIT = 20
MIB = 1 << 20


class Ran:
    def __init__(self, command, status, out, err):
        self.command, self.status, self.out, self.err = list(command), status, out, err

    def said(self):
        return (f"`{' '.join(self.command)[:200]}` exited {self.status} and wrote {self.out[-800:]!r} to its "
                f"standard output and {self.err[-1200:]!r} to its standard error")


def bind(source, target, readonly=False):
    return f"type=bind,src={source},dst={target},options=rbind:{'ro' if readonly else 'rw'}"


def tmpfs(target, mib):
    return f"type=tmpfs,src=tmpfs,dst={target},options=size={mib}m:mode=1777"


def mount_points(root, mounts):
    """Each mount's place made in the root, where the image has none, by the test's own user: made
    by the runtime it would be root's, and the folder could not be removed. One within a folder
    bound before it has its place there, not in the root."""
    bound = []
    for mount in mounts:
        got = dict(part.split("=", 1) for part in mount.split(","))
        if any(got["dst"].startswith(b + "/") for b in bound):
            continue
        if got["type"] == "bind":
            bound.append(got["dst"])
        target = Path(root) / got["dst"].lstrip("/")
        if got["dst"].startswith(("/run/", "/sys/", "/proc/", "/dev/")) or target.exists() or target.is_symlink():
            continue
        if got["type"] == "bind" and Path(got["src"]).is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
        else:
            target.mkdir(parents=True, exist_ok=True)


class Container:
    """One command in a container, from its start. `out` is a pipe when `piped`, else a file;
    `err` is always a file, read with `log()`."""

    def __init__(self, command, mounts=(), env=(), net=False, memory=None, cpus=None, devices=(),
                 piped=False, variant=None, root=None, base_env=None, swap=True):
        """`root` and `base_env` stand in for the image's, for the self-test."""
        if root is None:
            img = image(variant)
            root, base_env = img.root(), img.env()
        self.command = list(command)
        self.id = f"academia-test-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.folder = Path(tempfile.mkdtemp(prefix="academia-test-run-"))
        self.proc = None
        self.pid = None
        self.files = []
        self.made = False
        try:
            self.start(Path(root), list(base_env or []), list(mounts), list(env), net, memory, cpus, devices, piped,
                       swap)
        except (OSError, ValueError, KeyError) as e:
            quietly(self.stop)
            shutil.rmtree(self.folder, ignore_errors=True)
            raise Missing(f"`{' '.join(self.command)[:200]}` could not be started in a container: "
                          f"{type(e).__name__}: {e}") from None
        except AssertionError:
            quietly(self.stop)
            shutil.rmtree(self.folder, ignore_errors=True)
            raise

    def start(self, root, base_env, mounts, env, net, memory, cpus, devices, piped, swap):
        for name in ("fifo", "tmp"):
            (self.folder / name).mkdir()
        (self.folder / "tmp").chmod(0o1777)
        if not any(",dst=/tmp," in m for m in mounts):
            mounts = [bind(self.folder / "tmp", "/tmp"), *mounts]
        mount_points(root, mounts)
        mounts.append("type=cgroup,src=cgroup,dst=/sys/fs/cgroup,options=ro:nosuid:noexec:nodev")
        options = ["--rootfs", "--read-only", "--cwd", "/"]
        if not any(e.startswith("PATH=") for e in base_env):
            base_env = [*base_env, f"PATH={PATH}"]
        for e in [*base_env, *env]:
            options += ["--env", e]
        for m in mounts:
            options += ["--mount", m]
        for d in devices:
            options += ["--device", d]
        if net:
            options.append("--net-host")
        if memory:
            options += ["--memory-limit", str(memory * MIB)]
        self.made = True    # from here on containerd may hold it, whatever becomes of this
        ctr("container", "create", *options, root, self.id, *self.command)
        try:
            spec = json.loads(ctr("container", "info", self.id).stdout)["Spec"]
        finally:
            ctr("container", "rm", self.id, check=False)
        linux = spec["linux"]
        linux["namespaces"] = [n for n in linux["namespaces"] if n["type"] != "cgroup"] + [{"type": "cgroup"}]
        if cpus:
            # `ctr container create` has no option for it, as `ctr run` has.
            linux["resources"].setdefault("cpu", {})["cpus"] = cpus
        if memory and not swap:
            # The runtime's `swap` is the limit of memory and swap together.
            linux["resources"]["memory"]["swap"] = memory * MIB
        # Exactly the command: an argument that looks like an option of ctr's is the command's.
        spec["process"]["args"] = self.command
        (self.folder / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
        err = open(self.folder / "err", "wb")
        self.files.append(err)
        if piped:
            out = subprocess.PIPE
        else:
            out = open(self.folder / "out", "wb")
            self.files.append(out)
        self.proc = subprocess.Popen(
            ["ctr", "-n", namespace(), "run", "--rm", "--fifo-dir", str(self.folder / "fifo"),
             "--config", str(self.folder / "spec.json"), self.id],
            stdin=subprocess.PIPE if piped else subprocess.DEVNULL, stdout=out, stderr=err)

    def read(self, name):
        try:
            return (self.folder / name).read_bytes().decode("utf-8", "replace")
        except OSError:
            return ""

    def out(self):
        return self.read("out")

    def log(self):
        """What it has written to its standard error."""
        return self.read("err")

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def wait(self, timeout):
        """The exit status, or None when it has not ended within `timeout` seconds."""
        try:
            return self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            return None

    # --- what runs in it

    def init(self):
        """The host's number of the container's first process."""
        if self.pid is None:
            for line in ctr("task", "ls").stdout.splitlines():
                cols = line.split()
                if len(cols) >= 2 and cols[0] == self.id and cols[1].isdigit() and int(cols[1]) > 0:
                    self.pid = int(cols[1])
        if self.pid is None:
            raise Missing(f"containerd lists no task of `{' '.join(self.command)[:120]}`: {self.log()[-600:]!r}")
        return self.pid

    def processes(self):
        """The processes in the container: {(number, start time): {"parent", "command"}}."""
        return descendants(self.init())

    def inside(self, command, timeout=60):
        """`command` run in the container, beside what runs there: a Ran."""
        r = ctr("task", "exec", "--fifo-dir", self.folder / "fifo", "--exec-id", f"x-{uuid.uuid4().hex[:8]}",
                self.id, *command, check=False, timeout=timeout)
        return Ran(command, r.returncode, r.stdout, r.stderr)

    def cgroup(self, name):
        """A file of its cgroup, such as `memory.max`; fails where it cannot be read."""
        try:
            lines = Path(f"/proc/{self.init()}/cgroup").read_text(encoding="utf-8").splitlines()
            own = next(line[3:] for line in lines if line.startswith("0::"))
            return (Path("/sys/fs/cgroup") / own.lstrip("/") / name).read_text(encoding="utf-8").strip()
        except (OSError, StopIteration) as e:
            raise Missing(f"the {name} of the container's cgroup cannot be read: {type(e).__name__}: {e}") from None

    def killed_for_memory(self):
        """How many of its processes the kernel has killed for want of memory."""
        return count_of("oom_kill", self.cgroup("memory.events"))

    # --- its end

    def kill(self):
        """Every process in it killed with SIGKILL, and shown to have ended: what ran until then."""
        before = self.processes()
        if not before:
            raise Missing("nothing ran in the container when it was to be killed")
        self.signal("SIGKILL")
        left = wait_ended(before, STOP_WAIT)
        if left or self.wait(STOP_WAIT) is None:
            raise Missing(f"after SIGKILL these still run: {[p['command'][:200] for p in left.values()]}")
        return before

    def kill_only(self, processes):
        """Those processes alone killed with SIGKILL, and shown to have ended."""
        numbers = [str(inner(pid)) for pid, _ in processes]
        ran = self.inside(["/bin/sh", "-c", 'kill -9 "$@"', "sh", *numbers])
        left = wait_ended(processes, STOP_WAIT)
        if ran.status != 0 or left:
            raise Missing(f"after SIGKILL these still run: {[p['command'][:200] for p in left.values()]}; {ran.said()}")

    def signal(self, name):
        ctr("task", "kill", "-s", name, self.id, check=False)

    def end(self):
        """Ended, with SIGTERM and then SIGKILL; `ctr run` itself is killed where neither ends it."""
        if self.proc is None:
            return
        if self.proc.stdin and not self.proc.stdin.closed:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        failed = []
        for name in ("SIGTERM", "SIGKILL"):
            if not self.alive():
                return
            failed += every([lambda name=name: self.signal(name)])
            if self.wait(STOP_WAIT) is not None:
                return
        self.proc.kill()
        self.proc.wait()
        failed += remove_container(self.id)
        if failed:
            raise Missing(f"the container {self.id} could not be ended: {'; '.join(failed)}")

    def close_files(self):
        files, self.files = self.files, []
        all_of(*[f.close for f in files])

    def stop(self):
        """end(), and nothing of it left but its folder. Each part is tried, whatever became of
        the others."""
        steps = [self.end]
        if self.made:
            # Most often `ctr run --rm` has removed it already, which is no failure.
            steps.append(lambda: ctr("container", "rm", self.id, check=False))
        all_of(*steps, self.close_files)

    def forget(self, **kw):
        """stop(), and its folder removed."""
        all_of(self.stop, lambda: discard([self.folder], **kw))


def remove_container(ident):
    """The container `ident` ended and removed, with its task: what keeps it there, [] when it is
    gone. Only for a container that is known to be the caller's own."""
    failed = every([lambda: ctr("task", "kill", "-s", "SIGKILL", ident, check=False),
                    lambda: ctr("task", "rm", "-f", ident, check=False),
                    lambda: ctr("container", "rm", ident, check=False)])
    try:
        left = ident in ctr("container", "ls", "-q").stdout.split()
    except Missing as e:
        return [*failed, f"whether it is gone could not be read: {e}"]
    return [*failed, f"the container {ident} is still there"] if left else []


def run(command, mounts=(), timeout=RUN_WAIT, **kw):
    """`command` run to its end in a container: a Ran."""
    c = Container(command, mounts, **kw)
    own_kw = {k: v for k, v in kw.items() if k in ("root", "base_env", "variant")}
    try:
        status = c.wait(timeout)
        if status is None:
            quietly(c.stop)
            raise Missing(f"`{' '.join(command)[:200]}` did not end within {timeout} s: it wrote "
                          f"{c.out()[-400:]!r} and {c.log()[-800:]!r}")
        return Ran(command, status, c.out(), c.log())
    finally:
        if list(command[:1]) == ["chown"]:
            quietly(c.stop)
            shutil.rmtree(c.folder, ignore_errors=True)
        else:
            quietly(lambda: c.forget(**own_kw))


def roots_own(folder):
    """Whether anything in `folder` is another user's, as what a container wrote is."""
    if not hasattr(os, "getuid"):
        return False    # no Linux, and so no container that wrote anything
    me = os.getuid()
    for path, dirs, names in os.walk(folder, onerror=None):
        try:
            if os.lstat(path).st_uid != me or any(
                    os.lstat(os.path.join(path, n)).st_uid != me for n in [*dirs, *names]):
                return True
        except OSError:
            return True
    return False


def own(folders, **kw):
    """Hands what containers wrote in `folders` back to the test's own user."""
    todo = [f for f in folders if f.exists() and roots_own(f)]
    if todo:
        mounts = [bind(f, f"/tmp/own-{i}") for i, f in enumerate(todo)]
        # /tmp itself is a tmpfs here: the places the folders are bound at are made in it.
        run(["chown", "-R", "-h", f"{os.getuid()}:{os.getgid()}", *[f"/tmp/own-{i}" for i in range(len(todo))]],
            [tmpfs("/tmp", 1), *mounts], timeout=60, **kw)


def discard(folders, **kw):
    """Removes `folders`, with what containers wrote in them. What cannot be removed is noted, and
    fails no scenario (support/cleanup.py)."""
    quietly(lambda: own(folders, **kw))
    for f in folders:
        shutil.rmtree(f, ignore_errors=True)
        if f.exists():
            note(f"{f} could not be removed")


# --- processes


def stat(pid):
    """(parent, state, start time) of a process, from the host's /proc; None when it is gone."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    cols = text[text.rindex(")") + 2:].split()
    return int(cols[1]), cols[0], int(cols[19])


def descendants(first, ended=False):
    """`first` and every descendant that still runs: {(number, start time): {"parent", "command"}}.
    A zombie has ended, and is left out, unless `ended` asks for those too."""
    every = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            got = stat(int(entry))
            if got:
                every[int(entry)] = got
    out, todo = {}, [first]
    while todo:
        pid = todo.pop()
        if pid not in every:
            continue
        parent, state, began = every[pid]
        todo += [p for p, (up, _, _) in every.items() if up == pid]
        if state in "ZX" and not ended:
            continue
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
        except OSError:
            continue
        out[(pid, began)] = {"parent": parent, "command": command}
    return out


def running(processes):
    """Those of `processes` that still run. A zombie has ended."""
    out = {}
    for (pid, began), process in processes.items():
        got = stat(pid)
        if got and got[2] == began and got[1] not in "ZX":
            out[pid, began] = process
    return out


def wait_ended(processes, timeout):
    """Until none of `processes` still runs: what is left, {} if none."""
    deadline = time.monotonic() + timeout
    while True:
        left = running(processes)
        if not left or time.monotonic() > deadline:
            return left
        time.sleep(0.1)


def inner(pid):
    """The number a process of a container, `pid` on the host, has inside it."""
    try:
        return inner_of(Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace"))
    except OSError as e:
        raise Missing(f"the process {pid} has ended, or cannot be read: {e}") from None


def inner_of(status):
    for line in status.splitlines():
        if line.startswith("NSpid:") and len(line.split()) > 2:
            return int(line.split()[-1])
    raise Missing("the process is in no container: its NSpid gives no second number")


def count_of(name, text):
    """What a file of `<name> <count>` lines gives for `name`."""
    for line in text.splitlines():
        cols = line.split()
        if len(cols) == 2 and cols[0] == name and cols[1].isdigit():
            return int(cols[1])
    raise Missing(f"there is no {name} in {text!r}")


def own_processes(processes, first):
    """Of a container whose first process is not the server's: the server's own process, those it
    started itself, and all that those and it have started, each as `processes` gives them."""
    server = {k: p for k, p in processes.items() if p["parent"] == first and "serve" in p["command"].split()}
    if len(server) != 1:
        raise Missing(f"under the container's first process there is not one server: {processes}")
    found, parents = {}, {pid for pid, _ in server}
    direct = {k: p for k, p in processes.items() if p["parent"] in parents}
    while parents:
        new = {k: p for k, p in processes.items() if p["parent"] in parents}
        found.update(new)
        parents = {pid for pid, _ in new}
    return server, direct, found


class Watch:
    """Every process that has run in a container since the watch began, looked for ten times a
    second. What it found to run already, the server itself, is not counted."""

    def __init__(self, container, every=0.1):
        self.container, self.every = container, every
        self.first = container.init()
        self.before = set(descendants(self.first))
        self.seen = {}
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def look(self):
        now = {k: v for k, v in descendants(self.first).items() if k not in self.before}
        for key, value in now.items():
            # A process is its parent's copy until it runs its own program.
            parent = self.seen.get(key, value)["parent"]
            self.seen[key] = dict(value, parent=parent)
        return now

    def watch(self):
        while not self.done.wait(self.every):
            self.look()

    def new(self):
        """What runs now and did not when the watch began."""
        return self.look()

    def started(self):
        """The processes the server itself has started since the watch began, each the first of
        one piece of work: a child's own children are part of its work."""
        self.look()
        return {k: v for k, v in dict(self.seen).items() if v["parent"] == self.first}

    def wait_gone(self, timeout):
        """Until nothing that started since the watch began still runs: what is left, {} if none."""
        deadline = time.monotonic() + timeout
        while True:
            left = self.new()
            if not left or time.monotonic() > deadline:
                return left
            time.sleep(0.2)

    def stop(self):
        self.done.set()
        self.thread.join(5)


class CloseWatch(Watch):
    """A Watch that waits 5 ms between two looks, and counts a zombie as started, though not as
    running: for a process that may end soon after it began. A look took 4 ms on drome-ci, with 152
    processes there, so that it looked about 110 times a second (2026-12-01). It does not show how a
    process ended, and one that began, ended and was collected by its parent between two looks is
    not seen. There, a Python that did nothing but kill itself had gone 16 ms after its start, and
    one that first imported academia's training, or what lays cases out, after 64 ms at least.

    It looks once at a time, whoever asks. Two looks at once, its own and one that a step asked
    for, held each other up to 20 ms and more, and neither saw the child that had gone after 16."""

    def __init__(self, container, every=0.005):
        self.looking = threading.Lock()     # before the watch begins, which looks
        super().__init__(container, every)

    def look(self):
        with self.looking:
            found = {k: v for k, v in descendants(self.first, ended=True).items() if k not in self.before}
            for key, value in found.items():
                parent = self.seen.get(key, value)["parent"]
                self.seen[key] = dict(value, parent=parent)
        return running(found)
