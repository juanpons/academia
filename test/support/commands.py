"""The commands the steps run beside a server: `academia validate` in a container of the image
(BS-64), and, on the host, drome's check (BS-1) and build.py (BS-68, BS-69).

A command on the host that does not end in time is ended with all its processes, which are a
group of their own. A container it started is not one of them, and goes on. One is removed only
where it is shown to be the command's: build.py names its containers `academia-build-<its process
number>-<n>`, so one that was not there before and bears the number of the build that was started
is that build's. drome's check names and labels its own at random, which shows nothing. Every other
container that appeared meanwhile is left, and named in the failure: it may be another run's.
"""
import os
import signal
import subprocess

from support import data
from support.cleanup import quietly
from support.containers import bind, remove_container, run
from support.images import Missing, ctr

BUILDS = "academia-build-{pid}-"
END_WAIT = 10


def held():
    """The containers of the image's namespace; None when they could not be listed."""
    try:
        return set(ctr("container", "ls", "-q").stdout.split())
    except Missing:
        return None


def after_timeout(before, after, prefix):
    """(those shown to be the command's, those left) of the containers that appeared meanwhile,
    apart from the tests' own. `prefix` is how a container of the command's begins, or None."""
    new = {c for c in after - before if not c.startswith("academia-test-")}
    shown = {c for c in new if prefix and c.startswith(prefix)}
    return sorted(shown), sorted(new - shown)


def clear_up(before, prefix):
    """What became of the containers of a command that did not end, for its failure to say."""
    after = held()
    if before is None or after is None:
        return "its containers, if any, could not be listed, and none was removed"
    shown, others = after_timeout(before, after, prefix)
    said = []
    for ident in shown:
        failed = remove_container(ident)
        said.append(f"its container {ident} " + (f"could not be removed ({'; '.join(failed)})" if failed
                                                 else "was removed"))
    if others:
        said.append("these containers appeared meanwhile, are not shown to be its own, and were left: "
                    + ", ".join(others))
    return "; ".join(said) or "no container of it is left"


def signal_group(proc, name):
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, getattr(signal, name))
        else:
            proc.kill()
    except ProcessLookupError:
        pass


def end_group(proc):
    """The command and all its processes ended, and its output read to its end."""
    for name in ("SIGTERM", "SIGKILL"):
        signal_group(proc, name)
        try:
            proc.communicate(timeout=END_WAIT)
        except subprocess.TimeoutExpired:
            continue
        # It has ended; the rest of its group may not have.
        signal_group(proc, "SIGKILL")
        return


def host(command, timeout, containers=False, prefix=None, **kw):
    """`command` run on the host to its end: how it ran. `containers` where it may start some."""
    what = f"`{' '.join(map(str, command))[:300]}`"
    before = held() if containers else None
    try:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, encoding="utf-8", errors="replace",
                                start_new_session=hasattr(os, "killpg"), **kw)
    except OSError as e:
        raise Missing(f"{what} could not be run: {e}") from None
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        quietly(lambda: end_group(proc))
        left = clear_up(before, prefix.format(pid=proc.pid) if prefix else None) if containers else ""
        raise Missing(f"{what} did not end within {timeout} s" + (f"; {left}" if left else "")) from None
    return subprocess.CompletedProcess(command, proc.returncode, out, err)


def run_validate(world, arguments):
    """`academia validate` as BS-64's row says: how it ran."""
    folder = world.folder()
    kind, _, on = arguments.removeprefix("--kind ").partition(" ")
    (folder / "out").mkdir()
    mounts, command = [bind(folder, "/data", True)], ["academia", "validate", "--kind", kind]
    if on == "with no FILE, /run/drome/output holding a bad example":
        (folder / "out" / "output").write_bytes(data.line(data.ends_with_user(1)))
        mounts.append(bind(folder / "out", "/run/drome", True))
    elif on == "on a FILE that does not exist":
        command.append("/data/no-such-file")
        world.note(absent="/data/no-such-file")
    else:
        body = {"on BS-60's 10-line file": data.bad_file, "on BS-60's file without lines 3, 6 and 9": data.good_file,
                "on an empty file": lambda: b"", "on BS-60's file": data.bad_file}[on]()
        (folder / "file").write_bytes(body)
        command.append("/data/file")
    return run(command, mounts, timeout=120)
