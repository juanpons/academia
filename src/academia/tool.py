"""What a call of one of academia's tools reads and writes (TOOLS.md, T-11 to T-13): its artifacts and
its state as files, its failures as exceptions the server answers as error results, and the child
processes its work runs in. A server is either started by its client, over standard input and
output, or at an endpoint (FUNCTIONAL-SPECS.md, "Terms").

- **The artifacts** a call names are files: `/artifacts/<hex>` in a started server, and
  `<state>/artifacts/<hex>` at an endpoint, where the artifact routes put them. One the call makes
  is written under its digest to `/out/<hex>`, or beside those it read at an endpoint.
- **The checkpoint** is one file: `/state/checkpoint.tar` where there is a `/state`, or
  `<state>/<key>/checkpoint.tar` at an endpoint, the key the digest of the arguments that key it
  (FS-25). A call with no place for one writes none.
- **A failure** is `Failed`, with its class; a complaint about an artifact the call was given is
  `Complained`, with that artifact's digest (FS-17). Raised in the child, either is
  written to `ended.json` in the call's scratch folder and raised again by the parent.
- **The steps** the child has trained are lines of `status.jsonl`, which the parent reads once a
  second and hands on as the task's status (FS-24).

Nothing here imports MCP: the children that train import this module and no server."""
import argparse
import contextlib
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from academia import cgroup, files, temporary

RESOURCES = "/run/tool/resources.json"
ARTIFACTS, OUT, STATE = "/artifacts", "/out", "/state"
CHECKPOINT = "checkpoint.tar"
ENDED = "ended.json"
STATUS = "status.jsonl"
PREFIX = "sha256:"
CHUNK = 1 << 20


class Failed(Exception):
    """The call cannot be done, for a reason of the class `cls` (TOOLS.md, T-5)."""

    def __init__(self, cls, reason):
        super().__init__(reason)
        self.cls, self.reason = cls, reason


class Complained(Exception):
    """An artifact the call was given is not what the tool reads (FS-17)."""

    def __init__(self, artifact, reason):
        super().__init__(reason)
        self.artifact, self.reason = named(artifact), reason


class Cancelled(Exception):
    """The call's task was cancelled: its work has stopped."""


def fail(cls, reason):
    print(f"academia: {cls}: {reason}", file=sys.stderr, flush=True)
    raise Failed(cls, reason)


def complain(digest, reason):
    print(f"academia: the artifact {named(digest)}: {reason}", file=sys.stderr, flush=True)
    raise Complained(digest, reason)


def hex_of(digest):
    """The hexadecimal digest of `sha256:<hex>`, or of the hex itself."""
    return digest[len(PREFIX):] if digest.startswith(PREFIX) else digest


def named(digest):
    return digest if digest.startswith(PREFIX) else PREFIX + digest


def is_hex(text):
    return len(text) == 64 and all(c in "0123456789abcdef" for c in text)


def artifact_of(value):
    """The digest of an argument that names an artifact, {"artifact": "sha256:<hex>", "bytes": n}
    (TOOLS.md, T-11), as its hex; None for any other value."""
    name = value.get("artifact") if isinstance(value, dict) else None
    if isinstance(name, str) and name.startswith(PREFIX) and is_hex(name[len(PREFIX):]):
        return name[len(PREFIX):]
    return None


def artifacts_of(value):
    """The digests of an argument that is a list of artifacts, in order; None for any other value.
    An entry may be a list of them that is not empty, read as if each were an entry: several of a
    client's inputs given as one argument, a list among them, are the list of them all. A list
    within such a list is none (FS-3)."""
    if not isinstance(value, list) or [] in value:
        return None
    out = [artifact_of(one) for v in value for one in (v if isinstance(v, list) else [v])]
    return None if None in out else out


@dataclass
class Call:
    """Where one call reads and writes, and what it was given to train on."""
    artifacts: str = ARTIFACTS
    out: str = OUT
    # The checkpoint's file, or None for a call with no place for one.
    checkpoint: str | None = None
    # The GPUs and the processors of /run/tool/resources.json, for a started server.
    gpus: list = field(default_factory=list)
    cpus: float | None = None
    # The device of a server at an endpoint (FS-23); None for a started server.
    device: str | None = None
    # A folder the call reads in that is another's to remove, and so is held as long as it runs:
    # the one that holds the temporary state of a server with no --state (FS-70).
    within: str | None = None
    # The name its child writes a checkpoint under before it is whole, beside where it goes, and
    # why none can be written there, where its folder could not be locked (Call.working).
    part: str | None = None
    unlocked: str | None = None

    def doc(self):
        return asdict(self)

    def path(self, digest):
        """The file of an artifact the call names; the call ends when it is not there."""
        p = Path(self.artifacts) / hex_of(digest)
        if not is_hex(hex_of(digest)) or not p.is_file():
            fail("underspecified", f"the artifact {named(digest)} is not among those this call was sent")
        return p

    def emit(self, src, watching=None):
        """The file `src` as an artifact the call made: moved under its digest, and the object
        that names it in a result (T-11). A cancel stops it as it hashes and as it writes, and
        leaves no part of one."""
        watching = watching or Watch()
        h, size = hashlib.sha256(), 0
        with open(src, "rb") as f:
            for chunk in watching.chunks(f):
                h.update(chunk)
                size += len(chunk)
        out = Path(self.out)
        out.mkdir(parents=True, exist_ok=True)
        with temporary.mine.file(out, watching.look) as new, open(src, "rb") as f:
            for chunk in watching.chunks(f):
                new.write(chunk)
            new.becomes(out / h.hexdigest())
        Path(src).unlink(missing_ok=True)
        return {"artifact": PREFIX + h.hexdigest(), "bytes": size}

    def read_checkpoint(self, dest):
        """The checkpoint copied to `dest`: False when there is none."""
        if not self.checkpoint or not os.path.isfile(self.checkpoint):
            return False
        try:
            src = open(self.checkpoint, "rb")
        except FileNotFoundError:
            # Removed since by the good end of another run that shares it (FS-25).
            return False
        with src, open(dest, "wb") as out:
            shutil.copyfileobj(src, out, CHUNK)
        return True

    def write_checkpoint(self, src):
        """The file `src` as the checkpoint, whole or not at all. The call's child writes it, within
        what `working` holds."""
        if not self.checkpoint:
            return
        if self.unlocked is not None or self.part is None:
            raise OSError(f"no checkpoint can be written to {self.checkpoint}: "
                          f"{self.unlocked or 'its folder is not held'}")
        tmp = Path(self.checkpoint).with_name(self.part)
        try:
            shutil.copyfile(src, tmp)
            os.replace(tmp, self.checkpoint)
        finally:
            tmp.unlink(missing_ok=True)

    @contextlib.contextmanager
    def working(self, watch):
        """The call's work: its scratch folder. While it goes on, and after it as long as a process
        started for it still runs, the folders it needs are locked, and each such process holds
        the locks too, by `watch.keep`. At its end, what it made there is removed (FS-70). Where
        its checkpoint's folder cannot be locked, only the writing of one fails, as if it were
        that folder that could not be written to; where no scratch folder can be made, the call
        ends `transient`."""
        keep = watch.keep = temporary.Keep()
        try:
            if self.within:
                keep.hold(self.within)
            if self.checkpoint:
                try:
                    folder = Path(self.checkpoint).parent
                    # The folder of an endpoint's checkpoint is academia's own; `/state` is not.
                    self.part = keep.file(keep.hold(folder, make=is_hex(folder.name)))
                except OSError as e:
                    self.unlocked = str(e)
            try:
                work = keep.scratch(files.scratch_bases())
            except OSError as e:
                fail("transient", e.strerror or str(e))
            yield work
        finally:
            watch.keep = None
            keep.close()

    def finish(self, structured, watching):
        """The end of a run that went well, within `working`, so that its checkpoint's folder is
        locked: what it made is published, and only then is its checkpoint dropped. One cancelled
        by then has no result, and keeps its checkpoint (FS-6, T-9). What it answers."""
        structured = watching.publish(structured)
        watching.look()
        self.drop_checkpoint()
        return structured

    def drop_checkpoint(self):
        """A call that ends well leaves no checkpoint (FS-25)."""
        if self.checkpoint:
            Path(self.checkpoint).unlink(missing_ok=True)

    def kept(self):
        """Whether a checkpoint is there now."""
        return bool(self.checkpoint) and os.path.isfile(self.checkpoint)


def resources():
    """What `/run/tool/resources.json` gives a started server; {} when there is none."""
    try:
        with open(RESOURCES, encoding="utf-8") as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def state_key(tool, keyed):
    """The folder of a call's state at an endpoint: the digest of the tool and the arguments that
    key it (FS-25)."""
    content = json.dumps({"tool": tool, "stateKey": keyed}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def add_test_arguments(p):
    """The options of a tool whose call is a run that its server reads, and the run does not. They
    are taken for tests, and not listed."""
    # The seconds a run waits before it copies the files its call names by their paths (FS-71).
    p.add_argument("--test-copy-after", type=int, default=None, help=argparse.SUPPRESS)


# --- the child's end, and its steps


def mark(work, e):
    """What ended the child, for its parent."""
    doc = ({"complaint": {"artifact": e.artifact, "reason": e.reason}} if isinstance(e, Complained)
           else {"class": e.cls, "reason": e.reason})
    Path(work, ENDED).write_text(json.dumps(doc), encoding="utf-8")


def raise_marked(work):
    """Raises what the child marked, if it marked anything."""
    try:
        doc = json.loads(Path(work, ENDED).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(doc.get("complaint"), dict):
        raise Complained(doc["complaint"].get("artifact") or "", doc["complaint"].get("reason") or "")
    raise Failed(doc.get("class") or "transient", doc.get("reason") or "the training ended")


# The status of a process that SIGKILL ended.
KILLED = -9
TRAINING = "the training process"


def check_memory(what, code, kills):
    """Ends the call `budget` where the process `what`, which ended with the status `code` and which
    academia did not kill, was killed at its container's memory limit, as the guard would have
    (FS-35, FS-68). `kills` is cgroup.oom_kills() just before it was started, since the container
    counts every one since its own start. With no limit, such a kill is like any other."""
    limit = cgroup.limit()
    if code == KILLED and limit is not None and cgroup.oom_kills() > kills:
        fail("budget", f"memory: {what} was killed at the container's memory limit, {cgroup.mib(limit)} MiB")


def ended(work, code, what, kills):
    """Raises what ended the child `what`, whose status is `code`: that it was killed for want of
    memory (check_memory), whatever it had marked; else what it marked; else, where it ended with
    an error and said nothing of why, a failure of academia's own (FS-66)."""
    check_memory(what, code, kills)
    raise_marked(work)
    if code != 0:
        fail("transient", f"{what} ended with the status {code}, and said nothing of why")


def said(step, total, loss):
    """A task's status while it trains (FS-24)."""
    return f"step {step} of {total}, loss {loss:.4f}"


def note_step(work, step, total, loss, mark=False):
    """One trained step, appended for the parent; `mark` where a checkpoint is due."""
    with open(Path(work, STATUS), "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": step, "total": total, "loss": loss, "mark": bool(mark)}) + "\n")


class Steps:
    """The child's steps read as they are appended: `new()` gives those written since the last
    read, whole lines only."""

    def __init__(self, work):
        self.path, self.at = Path(work, STATUS), 0

    def new(self):
        try:
            with open(self.path, "rb") as f:
                f.seek(self.at)
                data = f.read()
        except OSError:
            return []
        end = data.rfind(b"\n") + 1
        self.at += end
        out = []
        for line in data[:end].splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
        return out


class Watch:
    """What a call's run is watched by: `status(step)` is told each step the child trained, and
    `progress(text)` how far a run that trains no step is; `cancelled()` says whether the run was
    cancelled. A call that is no run has none of them. `publish(structured)`, which its server
    sets, writes what a result names where else it goes, and answers the result that says so."""

    # The child that runs now, which a cancelled task kills, and what each child is to hold.
    proc = None
    keep = None

    def status(self, step):
        pass

    def progress(self, text):
        pass

    def cancelled(self):
        return False

    def publish(self, structured):
        return structured

    def look(self):
        """Raises Cancelled where the call was cancelled."""
        if self.cancelled():
            raise Cancelled()

    def chunks(self, file):
        """What the file holds, a chunk at a time, with a look before each is read."""
        while True:
            self.look()
            chunk = file.read(CHUNK)
            if not chunk:
                return
            yield chunk

    def wait(self, seconds):
        """Waits that long, and no longer once the call is cancelled, which it raises."""
        until = time.monotonic() + seconds
        while (left := until - time.monotonic()) > 0:
            self.look()
            time.sleep(min(left, 0.1))


def kill(proc):
    """The process and every descendant, which share its session."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    proc.wait()


def run(command, watch=None, tick=None, capture=False, env=None):
    """`command` run in a session of its own until it ends: its exit status, and with `capture`
    what it wrote, as (status, standard output, standard error). Once a second the child's new
    steps are handed to `watch`, `tick()` is called, and a cancelled call kills the child and
    raises `Cancelled`, as does a child that ended once the call was cancelled. A failure that
    `tick` raises kills the child too, unless it had ended by itself: its status is then what is
    answered. So a status that is answered is never that of a kill of academia's. What the child
    writes to its standard output goes to this process's standard error otherwise: a server's
    standard output is its MCP stream (T-13)."""
    watch = watch or Watch()
    if watch.cancelled():
        raise Cancelled()
    out = subprocess.PIPE if capture else sys.stderr
    proc = temporary.start(command, watch.keep, env, start_new_session=True, stdin=subprocess.DEVNULL, stdout=out,
                           stderr=subprocess.PIPE if capture else None, text=capture or None)
    watch.proc = proc
    try:
        # A cancel that came before the child was named above killed nothing, and is seen here; one
        # that comes after kills it.
        if watch.cancelled():
            raise Cancelled()
        while True:
            try:
                if capture:
                    o, e = proc.communicate(timeout=1)
                    code = proc.returncode
                else:
                    o = e = None
                    code = proc.wait(timeout=1)
                if watch.cancelled():
                    # The child a cancel killed ended before this loop looked: the call was
                    # cancelled, and did not fail with the status of a killed process (FS-6).
                    raise Cancelled()
                return (code, o, e) if capture else code
            except subprocess.TimeoutExpired:
                pass
            if tick:
                try:
                    tick()
                except Failed:
                    if proc.poll() is None:
                        raise
                    continue    # it has just ended, and its status says how
            if watch.cancelled():
                kill(proc)
                raise Cancelled()
    finally:
        if proc.poll() is None:
            kill(proc)


def now():
    return time.time()
