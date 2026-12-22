"""Part 1: a file under out/ is a copy of its artifact (FS-8; BS-87).

- **`--state` and `--files` are on one mount** (support/servers.py), so that a server could make a
  hard link from one to the other, and a test sees it where it does.
- **The same call** is made again with the same arguments, until its result names the artifact and
  path that the first one did. Where none of the 5 does, nothing is shown, and the step fails
  saying so (FS-8).
- **"Names out"** is a path that ends in `out` or goes on from it, or `out` alone in quotes or at
  the beginning of what a line says. The word in a sentence, as in "timed out", is none.
"""
import hashlib
import os
import re

from behave import given, then, when

from support import data, logs, mcp, phrases
from support.containers import own
from support.outcomes import check_key
from support.servers import Folders

NAMES_OUT = re.compile(r"/out(?![\w-])|(?<![\w-])out/|[\"'`]out[\"'`]|(?:^|: )out(?= (?:is|cannot|could|was)\b|:)", re.M)


def place(server):
    """The tiny model and two chat examples in the server's folder: the arguments that name them."""
    return {"model": server.place("tiny.tar", data.packed()),
            "examples": [server.place(f"{i}.json", data.line(data.example(i))) for i in (1, 2)]}


@given("the server's folder holds the tiny model and two chat examples")
def folder_holds(context):
    context.world.note(args=place(context.world.the_server()))


def train(context):
    """The call made and its run viewed once it has ended: what it names at `weights`."""
    w = context.world
    client = w.the_server().client(tasks=False)
    view = client.view(check_key(w.keep(client.call("train", w.noted("args")))))
    w.note(view=view)
    assert view.good().get("state") == "completed", f"the run was answered {view.said()}"
    named = phrases.at(view.good(), "result.weights")
    mcp.hex_of(named, "the view's result at `weights`")
    return named


def out_file(context):
    """(the file under out/, its artifact's digest), once the test may read and change it."""
    w = context.world
    server, named = w.the_server(), w.noted("made")
    digest = mcp.hex_of(named)
    assert named.get("path") == f"out/{digest}", f"the weights' path is {named.get('path')!r}, not out/{digest}"
    own([server.files])
    file = server.files / named["path"]
    assert file.is_file() and not file.is_symlink(), f"the result names {named['path']}, and {file} is no file"
    return file, digest


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@when('"train" is called for {steps:d} steps with "model" and "examples" as paths, declaring no tasks, and viewed '
      'once it has ended')
def train_viewed(context, steps):
    w = context.world
    w.note(args={**w.noted("args"), "steps": steps})
    w.note(made=train(context))


@when('one byte of the file at the result\'s "path" is changed in place')
def byte_changed(context):
    file, digest = out_file(context)
    assert sha256(file) == digest, f"{file.name} did not hold its artifact's bytes before it was changed"
    before = file.stat().st_ino
    with open(file, "r+b") as f:
        f.seek(file.stat().st_size // 2)
        byte = f.read(1)
        f.seek(-1, os.SEEK_CUR)
        f.write(bytes([byte[0] ^ 1]))
    assert sha256(file) != digest and file.stat().st_ino == before, "the file was not changed in place"


@then("a GET of that artifact answers the bytes of its digest")
def get_is_whole(context):
    w = context.world
    digest = mcp.hex_of(w.noted("made"))
    got = hashlib.sha256(w.the_server().get(digest)).hexdigest()
    assert got == digest, f"the GET of {digest} answered bytes whose SHA-256 is {got}"


@when('the same call is made again, {n:d} times at most, until its result names the same artifact and "path"')
def made_again(context, n):
    wanted = context.world.noted("made")
    others = []
    for _ in range(n):
        named = train(context)
        if (named["artifact"], named.get("path")) == (wanted["artifact"], wanted["path"]):
            return
        others.append((named["artifact"], named.get("path")))
    raise AssertionError(f"none of the {n} runs named {wanted['artifact']} and {wanted['path']} again, so nothing is "
                         f"shown: they named {others}")


def holds_its_bytes(context):
    file, digest = out_file(context)
    assert sha256(file) == digest, f"the SHA-256 of {file.name} is {sha256(file)}"
    return file, digest


@then("the file there has the artifact's SHA-256")
def file_is_whole(context):
    holds_its_bytes(context)


@when('that file is replaced with a hard link to the server\'s own file of the artifact in its "--state" folder')
def file_linked(context):
    file, digest = out_file(context)
    server = context.world.the_server()
    own([server.state])
    held = server.state / "artifacts" / digest
    assert held.is_file() and sha256(held) == digest, f"the server's state holds no whole artifacts/{digest}"
    # Removed first: to rename one name of a file over another of the same file does nothing.
    file.unlink()
    os.link(held, file)
    assert file.samefile(held) and file.stat().st_nlink == 2, f"{file} is no hard link to {held}"


@then("the file there has the artifact's SHA-256, and is a file of its own, apart from the server's")
def file_is_its_own(context):
    file, digest = holds_its_bytes(context)
    server = context.world.the_server()
    own([server.state])
    held = server.state / "artifacts" / digest
    assert held.is_file() and sha256(held) == digest, f"the server's state no longer holds artifacts/{digest} whole"
    assert not file.samefile(held) and file.stat().st_nlink == 1, (
        f"{file} has {file.stat().st_nlink} names, and is {'' if file.samefile(held) else 'not '}the server's own file")


@when('the same call is made on a server whose folder holds a file named "{name}", and viewed once it has ended')
def made_with_a_file(context, name):
    w = context.world
    folders = Folders(w.folder())
    (folders.files / name).write_text("This is no folder.\n", encoding="utf-8")
    args = w.noted("args")
    server = w.endpoint(folders=folders)
    w.note(args={**args, **place(server)})
    w.note(made=train(context))
    assert (folders.files / name).is_file(), f"the server's folder no longer holds a file named {name}"


@then('the view answers "{state}", its result naming the weights with no "{field}"')
def named_with_no_path(context, state, field):
    view, named = context.world.noted("view"), context.world.noted("made")
    assert view.good().get("state") == state and field not in named, f"the view was answered {view.said()}"


@then('that server\'s standard error names "{name}"')
def log_names(context, name):
    assert name == "out"
    log = logs.until(context.world.the_server().log, NAMES_OUT.search)
    assert NAMES_OUT.search(log), f"no line of the server's names {name}: it wrote {log[-1500:]!r}"
