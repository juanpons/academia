"""The memory of the container academia runs in, as its cgroup's files give it (FS-35, FS-36): its
limit, what the kernel cannot take back, and the most it has held."""
from pathlib import Path

ROOT = Path("/sys/fs/cgroup")
MIB = 1 << 20


def _read(name):
    try:
        return (ROOT / name).read_text(encoding="ascii").strip()
    except (OSError, ValueError):
        return None


def limit():
    """`memory.max` in bytes; None when it reads `max`, or there is no such file: no limit."""
    v = _read("memory.max")
    if v is None or v == "max":
        return None
    try:
        return int(v)
    except ValueError:
        return None


def held():
    """`anon` + `shmem` of `memory.stat` in bytes: what the kernel cannot take back by dropping
    the file cache; None when there is no such file."""
    v = _read("memory.stat")
    if v is None:
        return None
    stat = {}
    for line in v.splitlines():
        k, _, n = line.partition(" ")
        if n.strip().isdigit():
            stat[k] = int(n)
    return stat.get("anon", 0) + stat.get("shmem", 0)


def peak():
    """`memory.peak` in bytes, which counts the file cache too; None
    when there is no such file."""
    v = _read("memory.peak")
    try:
        return int(v) if v is not None else None
    except ValueError:
        return None


def oom_kills():
    """`oom_kill` of `memory.events`: how many of the container's processes the kernel has killed at its
    memory limit; 0 when there is no such file."""
    v = _read("memory.events") or ""
    for line in v.splitlines():
        k, _, n = line.partition(" ")
        if k == "oom_kill" and n.strip().isdigit():
            return int(n)
    return 0


def mib(n):
    return None if n is None else n // MIB
