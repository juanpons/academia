"""Part 2: a trial's report, and the sequences an example is trained as (FS-19, FS-36, FS-37, FS-67;
BS-21, BS-47, BS-48, BS-99 to BS-103).

- **A sequence's tokens** are those of its prompt and of what follows it, each made into tokens on
  its own. Where a scenario says Transformers gives them, the image's own does
  (support/laid_out.py); where it names a number, or an example of the tiny model's own template,
  support/tokens.py does.
- **"Each on its own"** is told from the two joined: the answers of the examples compared with
  Transformers begin with two spaces, and the comparison fails, showing nothing, where an answer
  has as many tokens either way.
- **"For the third, the second and the first answer"** is told by the tokens, which are all
  different, and so are those learnt.
"""
import json

from behave import given, then

from support import data, laid_out, mcp, phrases, tokens, weights
from support.outcomes import check

LIMIT = 512


# --- the examples


@given('"{name}", one training example of one answer')
def one_answer(context, name):
    context.world.name(name, data.line(data.one()))


@given('"{name}", one training example of a system message and three turns of a user message and an answer, each '
       'turn longer than the one before')
def three_turns(context, name):
    messages = data.chat()["messages"]
    assert [m["role"] for m in messages] == ["system"] + ["user", "assistant"] * 3
    turns = [len(messages[i]["content"] + messages[i + 1]["content"]) for i in (1, 3, 5)]
    assert turns == sorted(set(turns)), f"the turns are of {turns} characters"
    context.world.name(name, data.line(data.chat()))


EXAMPLES = {
    "a user message and an answer": (data.one, ["user", "assistant"]),
    "a system message, a user message and an answer": (data.with_system, ["system", "user", "assistant"]),
    "an assistant message, a user message and an answer": (data.greeted, ["assistant", "user", "assistant"]),
}


@given('"{name}", one training example of {messages}')
def example_of(context, name, messages):
    made, roles = EXAMPLES[messages]
    assert [m["role"] for m in made()["messages"]] == roles
    context.world.name(name, data.line(made()))


@given('"{name}", one artifact of JSON Lines of two training examples, of three answers and of one')
def two_examples(context, name):
    assert [len(tokens.answers(e["messages"])) for e in data.chats()] == [3, 1]
    context.world.name(name, data.lines(data.chats()))


def mixed_sequences():
    """{(line, message): its tokens} of BS-103's artifact."""
    return {(n, i): tokens.sequence(e["messages"], i)[0] for n, e in enumerate(data.mixed(LIMIT), 1)
            for i in tokens.answers(e["messages"])}


@given('"{name}", one artifact of JSON Lines whose line {n:d} holds two answers, its messages {a:d} and {b:d}, the '
       'sequence of message {c:d} alone being above {limit:d} tokens')
def one_too_long(context, name, n, a, b, c, limit):
    found = mixed_sequences()
    assert limit == LIMIT and c == b and [m for line, m in found if line == n] == [a, b]
    assert [at for at, size in found.items() if size > limit] == [(n, b)], f"the sequences are of {found} tokens"
    context.world.name(name, data.lines(data.mixed(limit)))
    context.world.note(tokens=found[n, b], lengths=found)


# --- the models


@given('"{name}", the tiny model packed with a chat template that writes an empty thinking block before each answer '
       'after the last user message, as it does where it is asked for an answer with thinking off, and none before '
       'any earlier answer')
def turns(context, name):
    context.world.name(name, data.packed(data.TURNS))


TEMPLATES = {
    "its own chat template": None,
    "a chat template that begins a conversation otherwise where it is asked for an answer": data.BEGINS_OTHERWISE,
    "a chat template that writes no assistant message, and no heading where it is asked for one": data.NO_ANSWERS,
    "a chat template that raises on a system message": data.NO_SYSTEM,
}


@given('"{name}", the tiny model packed with {template}, its "hf/config.json" then given twice its "hidden_size", so '
       'that it cannot be loaded')
def unloadable(context, name, template):
    context.world.name(name, weights.unloadable(data.packed(TEMPLATES[template])))


@given('"{name}", the tiny weights with their chat template taken out')
def no_template(context, name):
    context.world.name(name, weights.with_template(data.packed()))


@given('"{name}", the tiny weights with a chat template that does not parse in its place')
def broken_template(context, name):
    context.world.name(name, weights.with_template(data.packed(), data.BROKEN))


# --- the report


def report(context):
    """The report the last call's result names."""
    w = context.world
    named = w.last().good().get("report")
    body = w.the_server().fetch(named, "the result at `report`")
    try:
        doc = json.loads(body)
    except ValueError:
        doc = None
    assert isinstance(doc, dict), f"the report is no JSON document: {body[:300]!r}"
    return doc


def steps_of(doc):
    steps = doc.get("steps")
    assert isinstance(steps, list) and steps and all(
        isinstance(s, dict) and isinstance(s.get("tokens"), int) for s in steps), (
        f"the report gives no steps with their tokens: {mcp.short(doc)}")
    return steps


def above_zero(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0


@then('the result names at "report" one JSON document, and no "{field}"')
def names_report(context, field):
    doc = report(context)
    assert doc.get("made") == "trial", f"the report gives made as {doc.get('made')!r}, not trial (FS-36)"
    assert field not in context.world.last().structured(), f"the result names {field}"


@then('the report gives {n:d} steps, their tokens those of the {m:d} longest sequences of "{name}", longest first, '
      'each with "learnt" above 0 and below its tokens, and seconds above 0')
def report_steps(context, n, m, name):
    steps = steps_of(report(context))
    want = sorted(data.lengths(context.world.artifacts(name)), reverse=True)[:m]
    assert len(steps) == n and [s["tokens"] for s in steps] == want, f"its steps are {steps}; their tokens should be {want}"
    assert all(isinstance(s.get("learnt"), int) and above_zero(s["learnt"]) and s["learnt"] < s["tokens"]
               and above_zero(s.get("seconds")) for s in steps), f"its steps are {steps}"


@then('it gives "{a}", "{b}" and "{c}", each above 0')
def report_above_zero(context, a, b, c):
    doc = report(context)
    for path in (a, b, c):
        assert above_zero(phrases.at(doc, path)), f"the report gives no {path} above 0: {mcp.short(doc)}"


@then('it gives "memory.limitMiB" {limit:d} and "memory.peakMiB" above 0 and at most {most:d}')
def report_memory(context, limit, most):
    doc = report(context)
    peak = phrases.at(doc, "memory.peakMiB")
    assert phrases.equal(phrases.at(doc, "memory.limitMiB"), limit) and above_zero(peak) and peak <= most, (
        f"the report gives memory as {doc.get('memory')!r}")


@then('it gives the device "{device}" and a precision')
def report_device(context, device):
    doc = report(context)
    assert doc.get("device") == device and isinstance(doc.get("precision"), str) and doc["precision"], (
        f"the report gives the device {doc.get('device')!r} and the precision {doc.get('precision')!r}")


# --- what is over the limit


def over_limit(doc, want):
    """What keeps the report's `overLimit` from being `want`, [(digest, line, message, tokens)]."""
    over = doc.get("overLimit")
    if not (isinstance(over, list) and all(isinstance(o, dict) for o in over)):
        return [f"overLimit is {over!r}"]
    got = sorted((str(o.get("item")).removeprefix("sha256:"),
                  *(json.dumps(o.get(k, "none")) for k in ("line", "message", "tokens"))) for o in over)
    want = sorted((digest, *map(json.dumps, rest)) for digest, *rest in want)
    return [] if got == want else [f"the report lists {got} under overLimit, not {want}"]


@then('the report lists under "overLimit" exactly the two of "{name}", with their digests, "line" null, the "message" '
      'of their answers and {a:d} and {b:d} tokens, and no step has more than {most:d} tokens')
def report_over_limit(context, name, a, b, most):
    doc = report(context)
    want = []
    for body, n in zip(context.world.artifacts(name), (a, b), strict=True):
        (message,) = tokens.answers(json.loads(body)["messages"])
        want.append((mcp.digest_of(body)[7:], None, message, n))
    check(over_limit(doc, want), context.world.last())
    assert all(s["tokens"] <= most for s in steps_of(doc)), f"its steps are {doc['steps']}"


@then('the report lists under "overLimit" exactly one sequence, with the digest of "{name}", "line" {n:d}, "message" '
      '{i:d} and its tokens, and a step has the tokens of the sequence of message {j:d} of line {m:d}')
def report_one_over_limit(context, name, n, i, j, m):
    w = context.world
    doc, lengths = report(context), w.noted("lengths")
    check(over_limit(doc, [(mcp.digest_of(w.one(name))[7:], n, i, w.noted("tokens"))]), w.last())
    want = lengths[m, j]
    others = [size for at, size in lengths.items() if at not in ((m, j), (n, i))]
    assert want not in others, f"another sequence has {want} tokens too: {lengths}"
    got = sorted(s["tokens"] for s in steps_of(doc))
    assert want in got and got == sorted([want, *others]), f"its steps are of {got} tokens, not {sorted([want, *others])}"


# --- what Transformers makes of an example


def made_of(context, model, example):
    w = context.world
    return laid_out.sequences(w, weights.members(w.one(model)), w.one(example))


@then('the report\'s one step has as many tokens as Transformers gives the prompt of "{one}" and what follows it, '
      'each on its own, with "{model}"\'s template and thinking off')
def as_many_tokens(context, one, model):
    (row,) = made_of(context, model, one)
    steps = steps_of(report(context))
    assert len(steps) == 1, f"the report gives {len(steps)} steps"
    context.world.note(step=steps[0]["tokens"], row=row)
    assert steps[0]["tokens"] == laid_out.tokens_of(row), (
        f"the step has {steps[0]['tokens']} tokens, and Transformers gives {laid_out.tokens_of(row)}")


@then("fewer than it gives them with thinking on")
def fewer_tokens(context):
    w = context.world
    on = laid_out.tokens_of(w.noted("row"), "on")
    assert w.noted("step") < on, f"the step has {w.noted('step')} tokens, and with thinking on Transformers gives {on}"


@then('the report gives {n:d} steps, for the third, the second and the first answer of "{name}" in that order')
def steps_for_answers(context, n, name):
    w = context.world
    model = w.remake()[1]["model"].names[0]
    rows = made_of(context, model, name)[::-1]
    sizes = [laid_out.tokens_of(row) for row in rows]
    learnt = [row["off"]["learnt"] for row in rows]
    assert len(rows) == n and sizes == sorted(set(sizes), reverse=True) and len(set(learnt)) == n, (
        f"the test's example tells its answers apart by no number: {sizes}, of which learnt {learnt}")
    # An earlier answer, and no other, is written otherwise once more messages follow it.
    assert all(row["off"]["text"].endswith(data.EMPTY) and row["off"]["text"].count("<think>") == 1 for row in rows), (
        f"the template writes the prompts as {[row['off']['text'] for row in rows]}")
    steps = steps_of(report(context))
    w.note(rows=rows, steps=steps)
    assert len(steps) == n, f"the report gives {len(steps)} steps: {steps}"
    got = [s["tokens"] for s in steps]
    nearest = [min(range(n), key=lambda k, size=size: abs(sizes[k] - size)) for size in got]
    assert nearest == list(range(n)), f"its steps are of {got} tokens, and the answers', last first, {sizes}"


@then('each step\'s tokens are as many as Transformers gives the answer\'s prompt and what follows it, each on its '
      'own, with "{model}"\'s template and thinking off')
def steps_tokens(context, model):
    w = context.world
    assert w.remake()[1]["model"].names == [model]
    got, want = [s["tokens"] for s in w.noted("steps")], [laid_out.tokens_of(r) for r in w.noted("rows")]
    assert got == want, f"its steps are of {got} tokens, and Transformers gives {want}"


@then('each step\'s "learnt" is as many as it gives what follows the prompt')
def steps_learnt(context):
    w = context.world
    got, want = [s.get("learnt") for s in w.noted("steps")], [r["off"]["learnt"] for r in w.noted("rows")]
    assert got == want, f"its steps learn {got} tokens, and Transformers gives {want}"


@then("the report gives 1 step, its tokens as many as Transformers gives the answer's prompt, the first assistant "
      "message in it, and what follows the prompt, each on its own")
def greeted_step(context):
    w = context.world
    _, args = w.remake()
    (name,) = args["examples"].names
    (row,) = made_of(context, args["model"].names[0], name)
    first = json.loads(w.one(name))["messages"][0]
    assert first["role"] == "assistant" and first["content"] in row["off"]["text"], (
        f"the first assistant message is not in the prompt: {row['off']['text']!r}")
    steps = steps_of(report(context))
    w.note(steps=steps, rows=[row])
    assert [s["tokens"] for s in steps] == [laid_out.tokens_of(row)], (
        f"its steps are {steps}, and Transformers gives {laid_out.tokens_of(row)} tokens")


@then('its "learnt" is as many as it gives what follows the prompt')
def greeted_learnt(context):
    steps_learnt(context)
