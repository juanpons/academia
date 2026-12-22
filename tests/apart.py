"""Keeps academia's own tests apart from the host: no test makes, looks for or removes anything in a
folder of the host's own, whatever it starts. Every test module begins with

    from apart import set_up as setUpModule, tear_down as tearDownModule

and so, while its tests run:

- the temporary directory is a fresh one, here (`tempfile.tempdir`) and for every process they
  start (`TMPDIR`, and Windows' `TEMP` and `TMP`);
- `ACADEMIA_WORK` is another, and `/work` and `/state`, which no environment moves, are folders that
  do not exist;
- no memory is taken for a `test_end` (`ending.grab`), and no process's place among those the
  kernel would kill is changed (`ending.SCORE`). A process has neither, so no test may start one
  with `<where>:memory`;
- the cleanup of a folder that is not within the module's own fails the test. A process does not
  have this, nor another `/work`: none that the tests start begins a server (`serve.begun`). Only
  the tests of that itself call it, as `apart.begun`, with the cleanup replaced."""
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from academia import ending, files, serve, temporary, tool  # noqa: E402

undo = []
begun = serve.begun


def inside(path, root):
    return os.path.commonpath([os.path.realpath(path), root]) == root


def set_up():
    made = tempfile.TemporaryDirectory(prefix="academia-tests-", ignore_cleanup_errors=True)
    undo.append(made.cleanup)
    root = os.path.realpath(made.name)
    tmp, work = os.path.join(root, "tmp"), os.path.join(root, "work")
    os.mkdir(tmp)
    os.mkdir(work)
    clean = temporary.clean

    def guarded(folder, *args, **kw):
        # Not an assertion: what is raised here must end the test, and be caught by nothing.
        if not inside(folder, root):
            raise SystemExit(f"a test was about to clean up {folder}, which is not its own")
        return clean(folder, *args, **kw)

    def not_begun(**given):
        raise SystemExit("a test was about to begin a server, which cleans up the folders it uses")

    def grab():
        raise SystemExit("a test was about to take memory until the kernel kills a process")

    for p in (mock.patch.object(ending, "grab", grab),
              mock.patch.object(ending, "SCORE", os.path.join(root, "no-score")),
              mock.patch.dict(os.environ, {"TMPDIR": tmp, "TEMP": tmp, "TMP": tmp, "ACADEMIA_WORK": work}),
              mock.patch.object(tempfile, "tempdir", tmp),
              mock.patch.object(files, "WORK", os.path.join(root, "no-work")),
              mock.patch.object(tool, "STATE", os.path.join(root, "no-state")),
              mock.patch.object(temporary, "mine", temporary.Owner()),
              mock.patch.object(temporary, "clean", guarded),
              mock.patch.object(serve, "begun", not_begun)):
        p.start()
        undo.append(p.stop)


def tear_down():
    while undo:
        undo.pop()()
