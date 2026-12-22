"""Part 1: files of the server's folder in place of artifacts (FS-8, FS-9).

- **What lies outside the folder**, and how far it is shown that none of it was opened, is
  support/outside.py's. It is looked for once the call has ended, in all it was answered.
- **"Its other inputs good"** (BS-109): the tiny weights, and whatever else the tool needs, so that
  the path is all there is to refuse.
"""
import hashlib
import json
import time

from behave import given, then, when

from support import data, mcp, outside, phrases
from support.containers import bind, own, run
from support.outcomes import refuses
from support.phrases import quoted

CORPUS, MODEL = "corpus.txt", "tiny.tar"
EXAMPLES = ("one.json", "two.json")


# --- BS-8


@given("the server's folder holds a corpus file, the tiny model and two chat examples")
def folder_holds(context):
    w = context.world
    server = w.the_server()
    corpus = data.texts()[0]
    w.note(corpus=corpus, paths={
        "corpus": server.place(CORPUS, corpus),
        "model": server.place(MODEL, data.packed()),
        "examples": [server.place(name, data.line(data.example(i))) for i, name in enumerate(EXAMPLES, 1)]})


@when('"validate" is called with "kind" "{kind}" and "file" the corpus file\'s path')
def validate_by_path(context, kind):
    w = context.world
    client = w.the_server().client()
    w.note(by_path=client.call("validate", {"kind": kind, "file": w.noted("paths")["corpus"]}),
           by_artifact=client.call("validate", {"kind": kind, "file": w.the_server().give(w.noted("corpus"))}))


@when('"train" is called for {steps:d} steps with "model" and "examples" as paths, declaring no tasks')
def train_by_paths(context, steps):
    w = context.world
    paths = w.noted("paths")
    got = w.keep(w.the_server().client(tasks=False).call(
        "train", {"model": paths["model"], "examples": paths["examples"], "steps": steps}))
    run = got.good().get("run")
    assert run, f"train was answered no run: {got.said()}"
    w.note(run=run)


@when("the run is viewed once it has ended")
def view_once_ended(context):
    w = context.world
    client = w.the_server().client(tasks=False)
    deadline = time.monotonic() + mcp.CALL_WAIT
    while True:
        got = client.call("view", {"run": w.noted("run")})
        if got.good().get("state") != "working":
            break
        assert time.monotonic() < deadline, f"the run had not ended after {mcp.CALL_WAIT:.0f} s: {got.said()}"
        time.sleep(1)
    w.note(view=got)


@then('"validate" is answered as it is for the same file sent as an artifact')
def validated_alike(context):
    a, b = context.world.noted("by_path"), context.world.noted("by_artifact")
    assert a.good().get("result") == "pass", f"validate of a corpus file was answered {a.said()}"
    assert a.good() == b.good(), f"by its path it was answered {a.said()}, and as an artifact {b.said()}"


def weights_named(context):
    got = context.world.noted("view")
    assert got.good().get("state") == "completed", f"the run was answered {got.said()}"
    named = phrases.at(got.good(), "result.weights")
    return got, named, mcp.hex_of(named, "the view's result at `weights`")


@then('the view\'s result names the weights with a "path" under "{under}" whose file\'s SHA-256 is the artifact\'s '
      'digest')
def weights_have_a_path(context, under):
    got, named, digest = weights_named(context)
    server = context.world.the_server()
    path = named.get("path")
    assert isinstance(path, str) and path.startswith(under) and ".." not in path.split("/"), (
        f"the weights' path is {path!r}, not one under {under}: {got.said()}")
    assert path == f"{under}{digest}", f"the weights' path is {path!r}, not {under}{digest} (FS-8)"
    own([server.files])
    file = server.files / path
    assert file.is_file(), f"the server's folder holds no {path}"
    body = file.read_bytes()
    assert hashlib.sha256(body).hexdigest() == digest, f"the SHA-256 of {path} is not {digest}"
    assert len(body) == named["bytes"], f"{path} is {len(body)} bytes, named as {named['bytes']}"
    context.world.note(path=path, body=body)


@then('the view\'s text holds that "path"')
def view_text_holds_path(context):
    got = context.world.noted("view")
    assert context.world.noted("path") in got.text(), f"the view's text is {got.text()[:600]!r}"


@then("a GET of that artifact answers the same bytes")
def get_answers(context):
    _, _, digest = weights_named(context)
    assert context.world.the_server().get(digest) == context.world.noted("body"), "the GET answered other bytes"


# --- BS-9


@when('"validate" is called with "kind" "{kind}" and "file" the path {path}')
def validate_path(context, kind, path):
    w = context.world
    server = w.the_server()
    server.place(CORPUS, data.texts()[0])
    w.note(outside=outside.lay(server))
    w.keep(server.client().call("validate", {"kind": kind, "file": {"path": quoted(path)[0]}}))


@then("no file outside the server's folder was opened")
def nothing_opened(context):
    w = context.world
    call = w.last()
    found = outside.opened(w.noted("outside"), json.dumps([call.first.message, call.task, call.result])
                           + w.the_server().log())
    assert not found, "; ".join(found)
    result = call.structured()
    assert "result" not in result, f"the file was judged: {w.last().said()}"


# --- BS-109


@when('"{tool}", in "{argument}", is called with the path "{path}" and its other inputs good, by a client that '
      'declares tasks')
def call_with_path(context, tool, argument, path):
    w = context.world
    server = w.the_server()
    server.place(CORPUS, data.texts()[0])
    named, weights = {"path": path}, server.give(w.noted("weights"))
    args = {("train", "examples"): {"model": weights, "examples": [named], "steps": 4},
            ("pretrain", "text"): {"text": [named], "steps": 4},
            ("answer", "cases"): {"weights": weights, "cases": named}}[tool, argument]
    w.note(outside=outside.lay(server))
    w.keep(server.client().call(tool, args))


# --- BS-10


@when('"academia serve --files" is run on a fresh folder with no "--http"')
def serve_files(context):
    folder = context.world.folder()
    context.world.note(ran=run(["academia", "serve", "--files", "/files-root"], [bind(folder, "/files-root")],
                               timeout=60))


@then('it exits with a status that is not {status:d}, naming "{name}"')
def exits_not(context, status, name):
    ran = context.world.noted("ran")
    assert ran.status != status and refuses(ran.err, name), ran.said()
