"""A file of the folder a server was started with as `--files`, named by its path relative to it in
an artifact's place (FS-8, FS-9, FS-71): checked at the call, where nothing is opened, and checked
again and opened as a run copies it. Nothing outside the folder is ever opened.

A symbolic link may lead to another place of the folder. So a path is first resolved, its links
followed by their names alone, and judged; then the file it resolves to is opened one name at a
time from the folder, with no link followed: one put there since is an error, not a way out. The
path is then resolved and judged again, a few times, since a link put there may lead inside too."""
import errno
import json
import os
import stat

from academia import tool

# How many times a path whose links change as it is opened is resolved.
TRIES = 5
# What opening a name says that has become a link: ELOOP, or ENOTDIR where a folder was asked for.
LINKED = (errno.ELOOP, errno.ENOTDIR)
BY_NAME = os.open in os.supports_dir_fd     # not on Windows, where academia's own tests run too


def named(value):
    """Whether an argument's value gives a path in an artifact's place, whatever the path is."""
    return isinstance(value, dict) and "path" in value and "artifact" not in value


def resolved(folder, path):
    """Where `path` leads, its symbolic links followed and nothing opened. Ends the call
    `underspecified` where it is no path, there is no folder, it is absolute, or it leads outside
    the folder (FS-9)."""
    if not isinstance(path, str) or not path:
        tool.fail("underspecified", "a path is the text of a file's path, relative to the server's folder")
    if folder is None:
        tool.fail("underspecified", f"the path {path}: this server was started with no --files, and reads no "
                                    "file of its host; give the artifact, or start academia serve --http "
                                    "with --files <directory>")
    if os.path.isabs(path):
        tool.fail("underspecified", f"the path {path} is absolute: a path is relative to the folder the "
                                    "server was started with")
    try:
        if "\0" in path:    # which not every system refuses here
            raise ValueError("it holds a NUL")
        real = os.path.realpath(os.path.join(folder, path))
        inside = os.path.commonpath([folder, real]) == folder and real != folder
    except ValueError as e:     # one that holds a NUL, or text that is no Unicode
        tool.fail("underspecified", f"the path {json.dumps(path)} can be no file's: {e}")
    if not inside:
        tool.fail("underspecified", f"the path {path} leads outside the folder the server was started with")
    return real


def check(folder, path):
    """Ends the call `underspecified` where `path` may not be read, or names no file (FS-9). The file
    is not opened: what is wrong with it only when it is read is the run's to say (FS-71)."""
    if not os.path.isfile(resolved(folder, path)):
        tool.fail("underspecified", f"the path {path} names no file of the folder the server was started with")


def opened(folder, path):
    """The file at `path`, open to be read, the path checked again (FS-71). It ends the call
    `underspecified` where the path now leads outside the folder, and `capability` where the file
    is gone, is no file, or cannot be opened."""
    for left in reversed(range(TRIES)):
        real = resolved(folder, path)
        try:
            return open_at(folder, real)
        except OSError as e:
            if e.errno not in LINKED or not left:
                cannot_read(path, e)


def cannot_read(path, e):
    tool.fail("capability", f"the path {path} cannot be read: {e.strerror or e}")


def open_at(folder, real):
    """The file `real`, within `folder`, opened with no link followed below the folder. Raises
    OSError, with ELOOP or ENOTDIR where one of its names is a link."""
    if not BY_NAME:
        fd = os.open(real, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    else:
        *folders, name = os.path.relpath(real, folder).split(os.sep)
        # O_NONBLOCK, so that a FIFO put in the file's place is opened at once, and refused below.
        here = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            for part in folders:
                within = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=here)
                os.close(here)
                here = within
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=here)
        finally:
            os.close(here)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "it is no file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
