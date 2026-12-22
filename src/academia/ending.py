"""The argument `test_end`, taken for tests and not listed (FUNCTIONAL-SPECS.md, part 2, "Terms"):
`<where>:<how>` makes a part of a call really end, so that what follows is academia's own handling
of it (FS-66, FS-68, FS-69). Each part looks for its own name at the place where it would end.

`python -m academia.ending quantizer:<how>` is started in place of llama-quantize, which takes no
such argument."""
import argparse
import os
import signal
import sys

from academia import cgroup

# An error that nothing handles, SIGKILL, and memory taken until the kernel kills the process.
HOW = ("error", "killed", "memory")
# The call's own work in the server's process, which ends by an error alone.
SERVER = "server"
# What tells the converter, whose arguments are those of llama.cpp's own.
ENV = "ACADEMIA_TEST_END"
# What the kernel goes by as it picks the process to kill, and the most it can be.
SCORE = "/proc/self/oom_score_adj"
FIRST = "1000"
# How much memory is taken at a time.
PIECE = 16 << 20


def add_argument(p, *places):
    """The argument, for a tool whose call has these parts; any other value is refused at the call, and
    so is what problem() names."""
    p.add_argument("--test-end", default=None, help=argparse.SUPPRESS,
                   choices=[f"{where}:{how}" for where in places for how in (HOW[:1] if where == SERVER else HOW)])


def problem(end):
    """Why a call cannot be given the `test_end` `end`, though it is one of its tool's, or None: memory
    is taken only where the container has a limit, as FS-68 reads it, so never the host's."""
    if end is not None and end.partition(":")[2] == "memory" and cgroup.limit() is None:
        return f"test_end is {end}: the container has no memory limit, or none that can be read"
    return None


def asked(end, where):
    """Whether `end`, a call's `test_end` or None, is of this part."""
    return (end or "").partition(":")[0] == where


def grab():
    """A piece of memory, every byte of it written, so that the process really holds it."""
    return bytearray(b"\1") * PIECE


def take_memory():
    """Takes memory until the kernel kills this process, and only where it will: once it is the first
    that the kernel would kill, and its container has a limit, which is looked at again here, so
    that the host's memory is never taken, whatever the server found. Otherwise it takes none, and
    raises RuntimeError, as it does once it has taken twice the limit, which then holds no one."""
    try:
        # Never made: where there is no such file, there is no such kernel.
        fd = os.open(SCORE, os.O_WRONLY)
        try:
            os.write(fd, FIRST.encode())
        finally:
            os.close(fd)
        with open(SCORE, encoding="ascii") as f:
            score = f.read().strip()
    except (OSError, ValueError) as e:
        raise RuntimeError(f"test_end: no memory is taken: {SCORE} could not be raised: {e}") from e
    if score != FIRST:
        raise RuntimeError(f"test_end: no memory is taken: {SCORE} is {score}, and not {FIRST}")
    limit = cgroup.limit()
    if limit is None:
        raise RuntimeError("test_end: no memory is taken: the container has no memory limit, or none that can be read")
    held = []
    while len(held) * PIECE < 2 * limit:
        held.append(grab())
    raise RuntimeError(f"test_end: twice the memory limit, {cgroup.mib(limit)} MiB, was taken, and nothing was killed")


def here(end, where):
    """Ends this process, where `end` is of the part `where` that runs here; the server's part ends
    by the error alone, and never the server."""
    if not asked(end, where):
        return
    how = end.partition(":")[2]
    if where != SERVER and how == "killed":
        os.kill(os.getpid(), signal.SIGKILL)
    if where != SERVER and how == "memory":
        take_memory()
    raise RuntimeError(f"test_end {end}: it ends here, as the test asks")


if __name__ == "__main__":
    here(sys.argv[1], "quantizer")
