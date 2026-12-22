"""Part 1: a list of artifacts within a list of them (FS-3; BS-83, BS-108).

- **"The 8 examples as one list"** is the argument's one entry, a list of the 8, as "the first 3 as
  one list" is one of its entries.
- **The order** the examples are read in is told from any other: their digests are in no order.
- **The `inputSchema`** is read by support/schemas.py, and given whole calls: those made, and the
  same with the refused list in place of their `examples`, which is so all that is refused.
- **pretrain** is called in the pretraining's shape, with the items given first in an order that is
  not that of their digests, and then in another such order.
"""
from behave import given, then, when

from support import data, mcp, schemas, weights
from support.outcomes import check, error_problems

SHAPE = {"layers": 2, "hidden": 64, "heads": 4, "vocab": 512, "batch": 4, "seq_len": 128, "seed": 7}


def hexes(bodies):
    return [mcp.digest_of(b)[7:] for b in bodies]


# --- BS-83


@given("the tiny weights and {n:d} training examples, each an artifact")
def weights_and_examples(context, n):
    w = context.world
    examples = data.pairs()
    assert len(examples) == n and hexes(examples) != sorted(hexes(examples)), "the examples' digests are in order"
    w.name("examples", *examples)
    w.note(weights=data.packed(), made=[])


def train(context, steps, examples):
    """A run of `train` to its end with `examples` as its argument."""
    w = context.world
    server = w.the_server()
    args = {"model": server.give(w.noted("weights")), "examples": examples, "steps": steps}
    w.noted("made").append((args, w.keep(server.client().run("train", args))))


@when('"train" is called for {steps:d} steps with the first {n:d} examples as one list and the other {m:d} as entries '
      'of their own')
def train_mixed(context, steps, n, m):
    w = context.world
    named = w.the_server().give(w.artifacts("examples"))
    assert len(named) == n + m
    train(context, steps, [named[:n], *named[n:]])


@when('"train" is called for {steps:d} steps with the {n:d} examples as one list')
def train_one_list(context, steps, n):
    w = context.world
    named = w.the_server().give(w.artifacts("examples"))
    assert len(named) == n
    train(context, steps, [named])


def documents(context, calls):
    server = context.world.the_server()
    return [weights.document(weights.members(server.fetch(c.good().get("weights"), "the result at `weights`")))
            for c in calls]


@then('each result\'s "academia.json" gives "{field}" as the {n:d} digests in their order, and "{count}" {m:d}')
def each_gives(context, field, n, count, m):
    w = context.world
    made, want = w.noted("made"), hexes(w.artifacts("examples"))
    assert len(made) == 2 and len(want) == n == m
    for doc in documents(context, [call for _, call in made]):
        assert doc.get(field) == want and doc.get(count) == m, (
            f"its academia.json gives {field} as {doc.get(field)} and {count} as {doc.get(count)!r}, not {want}")


@then('the "inputSchema" of "{tool}" accepts the "{argument}" of both calls')
def schema_accepts(context, tool, argument):
    w = context.world
    schema = (w.the_server().client().tools().get(tool) or {}).get("inputSchema")
    assert isinstance(schema, dict), f"the server lists no {tool} with an inputSchema"
    w.note(schema=schema)
    for args, _ in w.noted("made"):
        assert argument in args
        found = schemas.problems(schema, args)
        assert not found, f"the inputSchema of {tool} refuses {mcp.short(args[argument], 300)}: {found[:3]}"


@then('it refuses a list within a list within "{argument}", and an empty list within it')
def schema_refuses(context, argument):
    w = context.world
    schema, (args, _) = w.noted("schema"), w.noted("made")[0]
    one = w.the_server().give(w.artifacts("examples"))[0]
    for what, value in (("a list within a list", [one, [one, [one]]]), ("an empty list", [one, []])):
        assert schemas.problems(schema, {**args, argument: value}), (
            f"the inputSchema accepts {what} within {argument}: {mcp.short(schema, 1500)}")


# --- BS-108


@given("the tiny weights and {n:d} text items, each an artifact")
def weights_and_text(context, n):
    w = context.world
    items = data.texts()
    assert len(items) == n
    w.name("items", *items)
    w.note(weights=data.packed())


@when('"train" is called with the weights and an empty list of "{argument}"')
def train_with_none(context, argument):
    w = context.world
    server = w.the_server()
    w.note(empty=w.keep(server.client().run("train", {"model": server.give(w.noted("weights")), argument: [],
                                                      "steps": 4})))


def orders(items):
    """Two orders of 4 items, neither that of their digests, the second with one item twice, once of
    them within a list."""
    a, b, c, d = sorted(items, key=mcp.digest_of)
    return [d, c, b, a], [c, a, [d, c], b]


@when('"pretrain" is called for {steps:d} steps with the {n:d} items, and again with them in another order, one of '
      'them twice and within a list')
def pretrain_twice(context, steps, n):
    w = context.world
    server = w.the_server()
    assert len(w.artifacts("items")) == n
    w.note(pretrained=[w.keep(server.client().run("pretrain", {**SHAPE, "text": server.give(text), "steps": steps}))
                       for text in orders(w.artifacts("items"))])


@then('"train" is answered an error result of the class "{cls}", its reason holding "{text}"')
def train_answered(context, cls, text):
    call = context.world.noted("empty")
    check(error_problems(call, cls) + ([] if text in call.text() else [f"its reason does not hold {text!r}"]), call)


@then('both results of "pretrain" have an "academia.json" that gives the same "{field}", each item once, in the '
      'order of their digests')
def same_items(context, field):
    w = context.world
    calls, want = w.noted("pretrained"), sorted(hexes(w.artifacts("items")))
    assert len(calls) == 2
    for doc in documents(context, calls):
        assert doc.get(field) == want, f"its academia.json gives {field} as {doc.get(field)}, not {want}"
