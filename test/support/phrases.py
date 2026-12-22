"""The scenarios' phrases, read: what a call is given, what an academia.json gives, and what a text
names. A list of them is read from its beginning to its end, one phrase at a time, joined by
commas, "and" and "with". One that is not known is an `Unknown`, never passed over, and the
self-test (test_steps.py) reads every phrase of every feature.
"""
import json
import re

NAMES = r'"(\w+)"(?: and "(\w+)")*'
NUMBER = r"-?\d+(?:\.\d+)?"
GONE = object()


class Unknown(Exception):
    """A phrase the steps do not know: a fault of the tests, not of academia."""


class Named:
    """What an argument is given by its name in the scenario: the artifacts called so."""

    def __init__(self, names, many):
        self.names, self.many = list(names), many

    def __eq__(self, other):
        return isinstance(other, Named) and (self.names, self.many) == (other.names, other.many)

    def __repr__(self):
        return f"Named({self.names}, {self.many})"


def read(text, known):
    """Each phrase of `text` in turn, by `known`, [(pattern, what it means)]: the meanings."""
    rest, out = text, []
    while True:
        rest = re.sub(r"^(?:\s|,|and\b|with\b)+", "", rest)
        if not rest:
            return out
        for pattern, meaning in known:
            m = re.match(rf"(?:{pattern})(?=$|,| and | with )", rest)
            if m:
                out.append(meaning(m))
                rest = rest[m.end():]
                break
        else:
            raise Unknown(f"no phrase is known for {rest!r}, in {text!r}")


def value(text):
    return json.loads(text)


def quoted(text):
    """Everything `text` holds in quotes."""
    return re.findall(r'"([^"]+)"', text)


def names(text):
    return re.findall(r'"(\w+)"', text)


# --- what a call is given: (argument, value), GONE to leave it out, or ("bad", what it is)


def whole(argument):
    return lambda m: (argument, int(m.group(1)))


GIVEN = [
    (r'the model ("\w+")', lambda m: ("model", Named(names(m.group(1)), False))),
    (rf"the examples ({NAMES})", lambda m: ("examples", Named(names(m.group(1)), True))),
    (r"the text an empty list", lambda m: ("text", [])),
    (rf"the text ({NAMES})", lambda m: ("text", Named(names(m.group(1)), True))),
    (r'whose last message is from "user"', lambda m: ("bad", "user")),
    (r'which holds no message from "user"', lambda m: ("bad", "no user")),
    (r"an example whose one sequence is of (\d+) tokens", lambda m: ("bad", int(m.group(1)))),
    (r"a text item", lambda m: ("bad", "text")),
    (r"(?:for )?(\d+) steps", whole("steps")),
    (r"(\d+) epochs", whole("epochs")),
    (r"rank (\d+)", whole("rank")),
    (r"seed (\d+)", whole("seed")),
    (rf"a learning rate of ({NUMBER})", lambda m: ("lr", float(m.group(1)))),
    (r"a checkpoint every (\d+)", whole("checkpoint_every")),
    (r'a "max_seq_len" of (\d+)', whole("max_seq_len")),
    (r"(\d+) layers", whole("layers")),
    (r"hidden size (\d+)", whole("hidden")),
    (r"(\d+) heads", whole("heads")),
    (r"a vocabulary of (\d+)", whole("vocab")),
    (r"a batch of (\d+) windows of (\d+) tokens",
     lambda m: ("", {"batch": int(m.group(1)), "seq_len": int(m.group(2))})),
    (r"no device", lambda m: ("device", GONE)),
    (r'the device "([^"]+)"', lambda m: ("device", m.group(1))),
    (r'no "(\w+)"', lambda m: (m.group(1), GONE)),
    (rf'"(\w+)" ({NUMBER}|true|false|"[^"]*")', lambda m: (m.group(1), value(m.group(2)))),
]


def given(text):
    """({argument: value}, what "bad" is or None) of a call's phrases."""
    args, bad = {}, None
    for argument, v in read(text, GIVEN):
        if argument == "bad":
            bad = v
        elif argument == "":
            args.update(v)
        else:
            args[argument] = v
    return args, bad


def with_given(args, text):
    """`args` changed by a call's phrases: (the arguments, what "bad" is or None)."""
    changes, bad = given(text)
    return {k: v for k, v in {**args, **changes}.items() if v is not GONE}, bad


# --- how "the fine-tune" and "the pretraining" are called

MADE = re.compile(
    r"(?:with (?P<before>.+?) )?(?:is|was) called on "
    r'(?P<where>it|that server again|that server|the second server|a server|'
    r'a started server with that "/state"(?: and that limit)?)'
    r'(?P<failed>, and was answered an error with the class "(?P<class>\w+)")?(?: (?P<after>.+?))?'
    r"(?P<viewed>, declaring no tasks, and is viewed once it has ended)?")


def made(text):
    m = MADE.fullmatch(text)
    if not m:
        raise Unknown(f"a call is made: {text!r}")
    return m


# --- what an academia.json gives: (path, how it is judged, with what)


def same(path, v=None):
    return lambda m: (path, "same", int(m.group(1)) if v is None else v(m))


GIVES = [
    (r'"(base)" as the digest of "(\w+)"', lambda m: (m.group(1), "digest", m.group(2))),
    (r'"(examples|items)" as the digests? of "(\w+)"(?: alone)?', lambda m: (m.group(1), "digests", m.group(2))),
    (r'"shape\.vocab" equal to the tokenizer\'s size', lambda m: ("shape.vocab", "tokenizer", None)),
    (r'"ggufLayers" equal to that block count, (\d+)', lambda m: ("ggufLayers", "blocks", int(m.group(1)))),
    (r"the targets", lambda m: ("lora.targets", "there", None)),
    (r'the device "([^"]+)"', same("device", lambda m: m.group(1))),
    (r"a learning rate of ([\d.]+)", same("lr", lambda m: float(m.group(1)))),
    (r"rank (\d+)", same("lora.rank")),
    (r"alpha (\d+)", same("lora.alpha")),
    (r"seed (\d+)", same("seed")),
    (r"(\d+) steps", same("steps")),
    (r"(\d+) tokens", same("tokens")),
    (r"(\d+) layers", same("shape.layers")),
    (r"hidden size (\d+)", same("shape.hidden")),
    (r"(\d+) heads", same("shape.heads")),
    (r"a vocabulary of (\d+)", same("shape.vocab")),
    (rf'"([\w.]+)" (?:as )?({NUMBER}|null|true|false|"[^"]*")', lambda m: (m.group(1), "same", value(m.group(2)))),
    # "the weights' "academia.json" gives "cpu"", in BS-27: its device.
    (r'"(cpu)"', same("device", lambda m: m.group(1))),
]


def gives(text):
    return read(text, GIVES)


ABSENT = object()


def at(doc, path):
    """What `doc` holds at a path such as `shape.vocab`; ABSENT where it holds nothing there."""
    for key in path.split("."):
        if not isinstance(doc, dict) or key not in doc:
            return ABSENT
        doc = doc[key]
    return doc


def equal(got, want):
    """Whether two JSON values are the same: 1 is not true, and 20 is 20.0."""
    if isinstance(got, bool) or isinstance(want, bool):
        return got is want
    return got == want


# --- what a text names: a pattern for each


def literal(text):
    return re.escape(text)


TOLD = [
    (r'the digest of "(\w+)"', lambda m: ("digest", m.group(1))),
    (r'the tokens of the sequence of "(\w+)"', lambda m: ("tokens", m.group(1))),
    (r"that sequence's tokens", lambda m: ("tokens", None)),
    (r"(step|layer) (\d+)", lambda m: ("match", rf"\b{m.group(1)}s? {m.group(2)}\b")),
    (r"(\d+) layers", lambda m: ("match", rf"\b{m.group(1)} (?:layers|blocks)\b|\bblock count\D{{0,12}}{m.group(1)}\b")),
    (r"(\d+) s", lambda m: ("match", rf"\b{m.group(1)}(?:\.0)? ?s(?:econds)?\b")),
    (r"(\d+)", lambda m: ("match", rf"(?<![\d.]){m.group(1)}(?![\d])")),
    (r'"([^"]+)"', lambda m: ("holds", m.group(1))),
]


def told(text):
    """What a text must name: [(how, what)]."""
    return read(text, TOLD)


def holds(text, name):
    """Whether `text` names `name`. An identifier is found whole, so that `seq_len` is not named by
    `max_seq_len`, nor `train` by `pretrain`; a number at either end of a name is whole as well, so
    that `2 GPUs` is not named by `12 GPUs`. Any other name, such as `test-gpu` or `--files`, is
    found as it is written."""
    if re.fullmatch(r"[A-Za-z_]\w*", name):
        return re.search(rf"(?<!\w){name}(?!\w)", text) is not None
    before = r"(?<!\d)" if name[0].isdigit() else ""
    after = r"(?!\d)" if name[-1].isdigit() else ""
    return re.search(before + re.escape(name) + after, text) is not None


def not_named(text, wanted, look):
    """What of `wanted`, a scenario's phrases, `text` does not name. `look(how, name)` gives the
    text or number that stands for a digest, or for tokens."""
    out = []
    for how, what in told(wanted):
        if how in ("digest", "tokens"):
            token = str(look(how, what))
            if not re.search(rf"(?<![0-9a-f]){re.escape(token)}(?![0-9a-f])", text):
                out.append(f"the {how} of {what}, {token}")
        elif how == "match":
            if not re.search(what, text):
                out.append(f"what matches {what}")
        elif not holds(text, what):
            out.append(what)
    return out
