"""Part 1: what a server lists, what it serves for drome, and the arguments it refuses.

- **An `inputSchema`** is read as JSON Schema writes it: `required`, and `anyOf` or `oneOf` of
  what else is required; `default` of a property.
- **A refused call** (BS-3) is sent the rest of what its tool needs, so that the argument in hand
  is all there is to refuse.
- **"No training or answering process was started"**: the server started no process from before
  the call to 3 seconds after its answer, looked for ten times a second.
- **The template** is compared byte for byte with the file here, and its calls are read from
  that text: one for each line `<name>: { class: <class> }` under `calls:`.
"""
import re
import time
from pathlib import Path

from behave import then, when

from support import data, mcp
from support.phrases import quoted

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = "drome://tool.yaml"
SKILL = "skill://drome-train-model/"
SKILL_FOLDER = ROOT / "specs" / "drome" / "skills" / "drome-train-model"
SETTLE = 3


# --- the tools and their arguments


@when("the client lists the tools")
def list_tools(context):
    context.world.note(tools=context.world.the_server().client().tools())


@then("the tools are {names}, and no other")
def the_tools_are(context, names):
    got = context.world.noted("tools")
    assert sorted(got) == sorted(quoted(names)), f"the server lists {sorted(got)}"


def schema(context, tool):
    tools = context.world.noted("tools")
    got = (tools.get(tool) or {}).get("inputSchema")
    assert isinstance(got, dict), f"the server lists no {tool} with an inputSchema: it lists {sorted(tools)}"
    return got


def requires(context, tool, *arguments):
    got = schema(context, tool)
    missing = [a for a in arguments if a not in (got.get("required") or []) or a not in (got.get("properties") or {})]
    assert not missing, f"the schema of {tool} does not require {missing}: {mcp.short(got)}"


@then('"{tool}" requires "{a}" and "{b}", with "rank" {rank:d} and "max_seq_len" {length:d} by default')
def requires_with_defaults(context, tool, a, b, rank, length):
    requires(context, tool, a, b)
    properties = schema(context, tool)["properties"]
    for name, want in (("rank", rank), ("max_seq_len", length)):
        got = (properties.get(name) or {}).get("default")
        assert got == want and not isinstance(got, bool), f"{tool} gives {name} the default {got!r}, not {want}"


@then('"{tool}" requires "{a}" and one of "{b}" and "{c}"')
def requires_one_of(context, tool, a, b, c):
    requires(context, tool, a)
    got = schema(context, tool)
    either = [sorted(o.get("required") or []) for o in got.get("anyOf") or got.get("oneOf") or []]
    assert sorted(either) == sorted([[b], [c]]) and not {b, c} & set(got["required"]), (
        f"the schema of {tool} does not require one of {b} and {c}: {mcp.short(got, 2000)}")


@then('"{a}" and "{b}" each require "{argument}"')
def each_require(context, a, b, argument):
    requires(context, a, argument)
    requires(context, b, argument)


@then('"{tool}" requires "{a}" and "{b}"')
def requires_both(context, tool, a, b):
    requires(context, tool, a, b)


# --- an argument a tool does not take

CLIENTS = {
    "of the revision 2025-06-18": (mcp.OLDER, False),
    "that declares no tasks": (mcp.MODERN, False),
    "that declares tasks": (mcp.MODERN, True),
}


@when('"{tool}" is called with {arguments} by a client {of}')
def call_by(context, tool, arguments, of):
    w = context.world
    server = w.the_server()
    if (tool, arguments) == ("pretrain", '"max_seq_len" 64'):
        args = {"text": server.give(data.texts()), "steps": 4, "max_seq_len": 64}
    elif (tool, arguments) == ("train", '"steps" "many"'):
        args = {"model": server.give(data.packed()), "examples": server.give(data.pairs()), "steps": "many"}
    elif (tool, arguments) == ("answer", '"model" the tiny weights'):
        weights = server.give(data.packed())
        args = {"model": weights, "weights": weights, "cases": server.give(data.cases(2))}
    elif (tool, arguments) == ("train", '"examples" holding a list within a list'):
        one, two, *_ = server.give(data.pairs())
        # One list within the argument's is taken (FS-3); a list within that one is not.
        args = {"model": server.give(data.packed()), "examples": [one, [one, [two]]], "steps": 4}
    elif (tool, arguments) == ("pretrain", '"text" holding an empty list'):
        args = {"text": [*server.give(data.texts()), []], "steps": 4}
    else:
        raise NotImplementedError(f"{tool} called with {arguments}")
    client = server.client(*CLIENTS[of])
    if client.revision == mcp.OLDER:
        client.open().ok()
    w.note(processes=w.watch())
    w.keep(client.call(tool, args))


@then("no training or answering process was started")
def no_process(context):
    time.sleep(SETTLE)
    started = context.world.noted("processes").started()
    assert not started, f"the server started {[p['command'][:200] for p in started.values()]}"


# --- what it serves for drome


@when('the client lists the resources and reads "{uri}"')
def list_and_read(context, uri):
    client = context.world.the_server().client()
    context.world.note(resources=client.resources(), texts={uri: client.text(uri)})


@when('the client lists the resources and reads each under "{prefix}"')
def list_and_read_under(context, prefix):
    client = context.world.the_server().client()
    listed = client.resources()
    context.world.note(resources=listed, texts={u: client.text(u) for u in listed if u.startswith(prefix)})


@when('the client reads every file of the skill "{name}"')
def read_skill(context, name):
    list_and_read_under(context, f"skill://{name}/")
    texts = context.world.noted("texts")
    assert f"skill://{name}/SKILL.md" in texts, (
        f"the server lists no skill {name}: it lists {sorted(context.world.noted('resources'))}")


def is_of_type(context, uri, kind):
    listed = context.world.noted("resources")
    assert uri in listed, f"the server does not list {uri}: it lists {sorted(listed)}"
    assert listed[uri].get("mimeType") == kind, f"{uri} is of type {listed[uri].get('mimeType')!r}, not {kind}"


@then('the list holds "{uri}" of type "{kind}"')
def list_holds(context, uri, kind):
    is_of_type(context, uri, kind)


@then('"{uri}" is of type "{kind}"')
def resource_is_of_type(context, uri, kind):
    is_of_type(context, uri, kind)


def same_bytes(text, path):
    want = path.read_bytes()
    got = text.encode("utf-8")
    at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
    assert got == want, (f"the text is not {path.relative_to(ROOT).as_posix()}: {len(got)} bytes and {len(want)}, "
                         f"which differ from byte {at}: {got[at:at + 60]!r} and {want[at:at + 60]!r}")


@then('the text is byte for byte "{path}"')
def text_is_file(context, path):
    same_bytes(context.world.noted("texts")[TEMPLATE], ROOT / path)


@then('its calls are {names}, each of class "{cls}"')
def template_calls(context, names, cls):
    text = context.world.noted("texts")[TEMPLATE]
    _, found, calls = text.partition("\n  calls:\n")
    assert found, f"the template gives no spec.calls: {text!r}"
    got = re.findall(r"^    (\w+): *\{ *class: *(\w+) *\}$", calls, re.M)
    assert len(got) == len(calls.strip().splitlines()), f"the template's calls could not all be read: {calls!r}"
    assert sorted(got) == sorted((n, cls) for n in quoted(names)), f"the template's calls are {got}"


def skill_files():
    return {SKILL + p.relative_to(SKILL_FOLDER).as_posix(): p for p in SKILL_FOLDER.rglob("*") if p.is_file()}


@then('the list is "{uri}" and one resource for each file of "{path}"')
def list_is(context, uri, path):
    assert ROOT / path == SKILL_FOLDER, f"the scenario's skill is {SKILL_FOLDER}"
    got, want = set(context.world.noted("resources")), {uri, *skill_files()}
    assert got == want, f"the server lists {sorted(got)}, not {sorted(want)}"


@then("each text is byte for byte its file's")
def each_text_is_its_file(context):
    texts, files = context.world.noted("texts"), skill_files()
    assert set(texts) == set(files), f"the texts read are of {sorted(texts)}, not of {sorted(files)}"
    for uri, text in texts.items():
        same_bytes(text, files[uri])


def lines(context):
    return [line for text in context.world.noted("texts").values() for line in text.splitlines()]


@then('a line holds "{a}" and "{b}"')
def line_holds_both(context, a, b):
    # "call" beside the call's own name, not a part of it.
    assert any(a in line and b in line.replace(a, "") for line in lines(context)), (
        f"no line of the skill holds {a!r} and {b!r}")


@then('a line holds "{a}"')
def line_holds(context, a):
    assert any(a in line for line in lines(context)), f"no line of the skill holds {a!r}"


@then("no file holds {names}")
def no_file_holds(context, names):
    found = [(uri, n) for uri, text in context.world.noted("texts").items() for n in quoted(names) if n in text]
    assert not found, f"the skill's files hold {found}"
