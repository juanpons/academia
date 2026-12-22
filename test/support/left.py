"""What servers keep in the folders they share, and what one that was killed left there (FS-70).

- **Whole** is what the specs name, where they say it lies: an artifact, `artifacts/<hex>` of the
  `--state` folder; a checkpoint, `checkpoint.tar` of that folder or of a folder named by a digest
  in it; and a file `out/<hex>`. The folders they lie in are the servers' own, and lasting too.
- **What a killed server left** is whatever the folders hold, at any depth, that they did not hold
  before it started, and that is not lasting: its scratch folders and all in them, its partial
  files, the files it locks. The specs name none of them, so nothing is assumed of their names,
  and no id is looked for. A lock's file is one of them, where there was one.
- **A partial file** is told by what it holds: the first bytes of the artifact, one or more, and
  no more than were sent.
- **A run's folder** is a folder, at any depth, that came after its call, and that every look since
  has found: of those, the ones nearest the top. What another run makes meanwhile within its own
  folder lies deeper, where the server makes both runs' folders alike.
- **What cannot be read is never passed over**: a folder or a file of another user's raises
  PermissionError, for the caller to look again. What has gone meanwhile is not there.
"""
import hashlib
import os
import re
import stat
from pathlib import Path

HEX = re.compile(r"[0-9a-f]{64}")
CHECKPOINT = "checkpoint.tar"


def inside(folder):
    return sorted(folder.iterdir()) if folder is not None and folder.is_dir() else []


def keys(state):
    """The folders of checkpoints in a `--state` folder."""
    return [p for p in inside(state) if HEX.fullmatch(p.name) and p.is_dir()]


def whole(state=None, out=None):
    """{"artifact": [...], "checkpoint": [...], "out": [...]}: what is whole, by its kind."""
    return {"artifact": [p for p in inside(state and state / "artifacts") if HEX.fullmatch(p.name) and p.is_file()],
            "checkpoint": [p / CHECKPOINT for p in [*([state] if state else []), *keys(state)]
                           if (p / CHECKPOINT).is_file()],
            "out": [p for p in inside(out) if HEX.fullmatch(p.name) and p.is_file()]}


def lasting(state, out):
    """What is whole, and the folders it lies in."""
    return {p for paths in whole(state, out).values() for p in paths} | {
        p for p in (state / "artifacts", out, *keys(state)) if p.is_dir()}


def failed(error):
    if not isinstance(error, (FileNotFoundError, NotADirectoryError)):
        raise error


def everything(folder):
    """Every file and folder within `folder`, at any depth."""
    return {Path(at) / name for at, dirs, files in os.walk(folder, onerror=failed) for name in [*dirs, *files]}


def left(before, now, state, out):
    """What of `now` was not there `before` and is not lasting: both are everything()'s."""
    return now - before - lasting(state, out)


def there(paths):
    """Those of `paths` that are still there, a link that leads nowhere among them."""
    out = []
    for path in sorted(paths):
        try:
            path.lstat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        out.append(path)
    return out


def holding(paths, body, sent):
    """The files among `paths` that hold the first bytes of `body`: one or more, and `sent` at most."""
    out = []
    for path in sorted(paths):
        try:
            at = path.lstat()
            if stat.S_ISREG(at.st_mode) and 0 < at.st_size <= sent:
                got = path.read_bytes()
                if 0 < len(got) <= sent and body.startswith(got):
                    out.append(path)
        except FileNotFoundError:
            continue
    return out


def folders(top):
    """{folder: its inode} of every folder within `top`, at any depth; a link is none."""
    out = {}
    for path in everything(top):
        try:
            at = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISDIR(at.st_mode):
            out[path] = at.st_ino
    return out


def run_folders(before, looks):
    """A run's folders, as the module says: `before` its call, and at each of `looks` since, what
    folders() gave."""
    found = set.intersection(*[set(look.items()) for look in looks]) - set(before.items())
    nearest = min((len(path.parts) for path, _ in found), default=0)
    return sorted(path for path, _ in found if len(path.parts) == nearest)


def digests(paths):
    """{path: the SHA-256 of what it holds}."""
    return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def changed(noted):
    """What of `noted`, {path: SHA-256}, is no longer byte for byte as it was."""
    out = []
    for path, digest in noted.items():
        if not Path(path).is_file():
            out.append(f"{path} is gone")
        elif digests([path])[path] != digest:
            out.append(f"{path} holds other bytes")
    return out
