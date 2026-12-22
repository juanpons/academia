"""What lies outside a server's folder, and whether any of it was opened (FS-9, FS-71).

Outside are three files, each holding a word of its own: `../x` and `../outside/x`, beside the
folder on the host and in the container, and the container's `/etc/hostname`. "No file outside the
server's folder was opened" is shown as far as a test outside the server can show it: none of the
words is in the answer or in what the server wrote, and the files' times of last access, set before
their times of change, have not moved, as a read would have moved them. An open that reads nothing
is not seen, nor, on a filesystem that keeps no times of access (`noatime`), a read whose words are
told nowhere.
"""
import os
import uuid


def lay(server):
    """The three files made anew: {file: (its word, its time of last access)}."""
    words = {}
    folder = server.parent / "outside"
    folder.mkdir(exist_ok=True)
    folder.chmod(0o755)
    for file in (server.parent / "x", folder / "x", server.hostname):
        word = f"outside-{uuid.uuid4().hex}"
        file.write_text(word + "\n", encoding="utf-8")
        file.chmod(0o644)
        at = file.stat()
        os.utime(file, (at.st_mtime - 7200, at.st_mtime - 3600))
        words[file] = word, file.stat().st_atime_ns
    return words


def opened(words, said):
    """What shows that a file outside was opened, in `said` or on the files: [] where nothing does."""
    out = [f"what {file} outside the folder holds is in the answer or the server's log"
           for file, (word, _) in words.items() if word in said]
    return out + [f"{file} was read: its time of last access moved"
                  for file, (_, accessed) in words.items() if file.stat().st_atime_ns != accessed]
