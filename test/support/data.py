"""What the scenarios give academia: examples, text, cases, and the tiny model packed with one
chat template or another. All of it is the same in every run."""
import json
import random
import shutil
import tempfile
from pathlib import Path

from support import tokens
from support.containers import bind, discard, own, run, tmpfs
from support.images import Missing, image

COLOURS = ("red", "green", "blue", "white", "black", "grey", "brown", "pink", "gold", "orange")
SYSTEM = "You answer with the colour of the item asked about."
PROSE = "The quick brown fox jumps over the lazy dog, and nobody in the garden minds at all."

# --- chat templates. Each lays a whole conversation out as the tiny model's own does, but:

OFF = "enable_thinking is defined and enable_thinking is false"
BODY = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
# it opens each answer with a thinking tag unless thinking is off, in a conversation as in a prompt;
THINKING = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
            "{% if m['role'] == 'assistant' and not (" + OFF + ") %}<think>\n{% endif %}"
            "{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n"
            "{% if not (" + OFF + ") %}<think>\n{% endif %}{% endif %}")
# it raises when a conversation has no user message;
NEEDS_USER = ("{% set ns = namespace(user=false) %}{% for m in messages %}{% if m['role'] == 'user' %}"
              "{% set ns.user = true %}{% endif %}{% endfor %}"
              "{% if not ns.user %}{{ raise_exception('there is no user message') }}{% endif %}" + BODY)
# it raises unless thinking is off;
NEEDS_OFF = "{% if not (" + OFF + ") %}{{ raise_exception('thinking is not off') }}{% endif %}" + BODY
# it writes an empty thinking block before each answer after the last user message, and where it
# is asked for an answer with thinking off, but none before any earlier answer;
EMPTY = "<think>\n\n</think>\n\n"
TURNS = ("{% set ns = namespace(last=-1) %}{% for m in messages %}{% if m['role'] == 'user' %}"
         "{% set ns.last = loop.index0 %}{% endif %}{% endfor %}"
         "{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
         "{% if m['role'] == 'assistant' and loop.index0 > ns.last %}" + EMPTY + "{% endif %}"
         "{{ m['content'] }}<|im_end|>\n{% endfor %}"
         "{% if add_generation_prompt %}<|im_start|>assistant\n{% if " + OFF + " %}" + EMPTY + "{% endif %}{% endif %}")
# it begins a conversation otherwise where it is asked for an answer;
BEGINS_OTHERWISE = ("{% if add_generation_prompt %}<|im_start|>system\nAn answer is asked for.<|im_end|>\n"
                    "{% endif %}" + BODY)
# it writes no assistant message, and no heading where it is asked for one;
NO_ANSWERS = ("{% for m in messages %}{% if m['role'] != 'assistant' %}<|im_start|>{{ m['role'] }}\n"
              "{{ m['content'] }}<|im_end|>\n{% endif %}{% endfor %}")
# it does not parse, and so is none;
BROKEN = "{% for m in messages %}{{ m['content'] }"
# it raises on a system message.
NO_SYSTEM = ("{% for m in messages %}{% if m['role'] == 'system' %}"
             "{{ raise_exception('a system message is not taken') }}{% endif %}{% endfor %}" + BODY)


# --- examples


def line(doc):
    return json.dumps(doc).encode()


def example(i, words=0, system=False):
    """Training example `i`, longer by `words` words; after a system message when asked."""
    messages = [{"role": "system", "content": SYSTEM}] if system else []
    return {"messages": [*messages,
                         {"role": "user", "content": f"Say the colour of item {i}." + " Please" * words},
                         {"role": "assistant", "content": f"Item {i} is {COLOURS[i % len(COLOURS)]}."}]}


def conversation(*messages):
    return {"messages": [{"role": role, "content": content} for role, content in messages]}


def asked(i, more=0):
    return f"Say the colour of item {i}." + " Please" * more


def said(i, more=0):
    """An answer about item `i`, longer by `more` times. It begins with two spaces, so that it has
    other tokens alone than joined to its prompt (support/tokens.py)."""
    return f"  Item {i} is {COLOURS[i % len(COLOURS)]}." + " It is so." * more


def one():
    """An example of one answer."""
    return conversation(("user", asked(1)), ("assistant", said(1)))


def with_system():
    return conversation(("system", SYSTEM), ("user", asked(1)), ("assistant", said(1)))


GREETING = "Good day to you."


def greeted():
    """An example that begins with an assistant message, which is no answer."""
    return conversation(("assistant", GREETING), ("user", asked(1)), ("assistant", said(1)))


def no_user():
    """No example: it holds no message from a user."""
    return conversation(("system", SYSTEM), ("assistant", said(1)))


def chat():
    """An example of a system message and three turns, each longer than the one before."""
    turns = [turn for k in (1, 2, 3) for turn in (("user", asked(k, 3 * k)), ("assistant", said(k, 3 * k)))]
    return conversation(("system", SYSTEM), *turns)


def chats():
    """Two examples, of three answers and of one."""
    return [chat(), one()]


def mixed(limit):
    """Examples, one per line. Line 2 holds two answers, its messages 1 and 3. Of all the sequences,
    that of its message 3 alone is above `limit` tokens."""
    two = conversation(("user", asked(2, 7)), ("assistant", said(2)), ("user", asked(3)),
                       ("assistant", "~" * limit))
    return [example(1), two, example(3)]


def ends_with_user(i):
    doc = example(i)
    doc["messages"].append({"role": "user", "content": f"And item {i + 1}?"})
    return doc


def pairs():
    """8 examples, each an artifact, their lengths all different."""
    return [line(example(i, words=3 * i)) for i in range(1, 9)]


def lengths(examples):
    """How many tokens the one sequence of each artifact, an example of one answer, has."""
    return [tokens.only(json.loads(e)["messages"]) for e in examples]


def long_example(size):
    """An example whose one sequence is of exactly `size` tokens, its answer a run of `~`, of one
    token each."""
    ask = {"role": "user", "content": f"Repeat the line {size} times."}
    n = size - tokens.only([ask, {"role": "assistant", "content": ""}])
    messages = [ask, {"role": "assistant", "content": "~" * n}]
    if tokens.only(messages) != size:
        raise AssertionError(f"the example made for {size} tokens has {tokens.only(messages)}")
    return line({"messages": messages})


def lines(docs):
    """JSON Lines: each of `docs` as JSON, or as it is when it is text."""
    return "".join((d if isinstance(d, str) else json.dumps(d)) + "\n" for d in docs).encode()


# BS-60's file: what is wrong with three of its 10 lines, by the line's number.
WRONG = {3: ends_with_user(3), 6: "this line is not JSON",
         9: {"messages": [{"role": "tool", "content": "The result."}, {"role": "assistant", "content": "Done."}]}}


def ten_lines(wrong=(3, 6, 9)):
    """BS-60's 10 lines, of which only `wrong` are wrong."""
    return [WRONG[n] if n in wrong else example(n) for n in range(1, 11)]


def bad_file():
    return lines(ten_lines())


def good_file():
    """BS-60's file without its three bad lines."""
    return lines(d for n, d in enumerate(ten_lines(), 1) if n not in WRONG)


def filled(size):
    """8 examples, one per line, then blank lines, which are skipped: `size` bytes in all."""
    body = lines(example(i) for i in range(1, 9))
    return body + b"\n" * (size - len(body))


# --- text


def text(seed, size):
    """About `size` bytes of sentences of made-up words, drawn from `seed`."""
    draw = random.Random(seed)
    words = ["".join(draw.choice("bcdfglmnprst") + draw.choice("aeiou") for _ in range(draw.randint(1, 4)))
             for _ in range(400)]
    out, n = [], 0
    while n < size:
        sentence = " ".join(draw.choices(words, k=draw.randint(5, 14))).capitalize() + ".\n"
        out.append(sentence)
        n += len(sentence)
    return "".join(out)


def texts():
    return [text(seed, 12_000).encode() for seed in range(1, 5)]


def documents(n, size=2_000, seed=20):
    """`n` documents, each after a line `---`."""
    return "".join(f"---\n{text(seed + i, size)}" for i in range(n)).encode()


def big(size=32 << 20):
    """At least `size` bytes of whole documents, each after a line `---`: the same 64, over and over."""
    some = documents(64, 16_000)
    return some * -(-size // len(some))


def printable():
    """64 printable characters drawn once from seed 7. No backslash: llama.cpp's tokenizer program
    may read one, in the text it is given, as the start of an escape."""
    return "".join(random.Random(7).choices([chr(c) for c in range(0x20, 0x7F) if chr(c) != "\\"], k=64))


# --- cases


def case(n, content=None, **more):
    return {"case": n, "item": {"messages": [{"role": "user", "content": content or f"What colour is item {n}?"}],
                                **more}}


def cases(n):
    return lines(case(i) for i in range(1, n + 1))


# --- the tiny model, packed


def tiny_files(folder, template=None, without=None):
    """The tiny model's files in `folder`, with the chat template `template` when given; `without`
    one of the files, or "template"."""
    folder.mkdir()
    for p in tokens.TINY.iterdir():
        if p.name != without:
            shutil.copyfile(p, folder / p.name)
    config = folder / "tokenizer_config.json"
    doc = json.loads(config.read_text(encoding="utf-8"))
    if without == "template":
        del doc["chat_template"]
    elif template:
        doc["chat_template"] = template
    config.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    for p in folder.iterdir():
        p.chmod(0o644)
    folder.chmod(0o755)
    return folder


def pack(options=(), **kw):
    """`academia pack` run on the tiny model's files: (how it ran, the tar it wrote or None)."""
    image()     # with none there is nothing to make files for
    work = Path(tempfile.mkdtemp(prefix="academia-test-pack-"))
    try:
        work.chmod(0o755)
        source, out = tiny_files(work / "in", **kw), work / "out"
        out.mkdir()
        out.chmod(0o777)
        ran = run(["academia", "pack", "/tmp/in", "/tmp/out/weights.tar", *options],
                  [tmpfs("/tmp", 256), bind(source, "/tmp/in", True), bind(out, "/tmp/out")])
        own([out])
        tar = out / "weights.tar"
        return ran, tar.read_bytes() if tar.is_file() else None
    finally:
        discard([work])


_packed = {}


def packed(template=None):
    """The tiny weights, or the tiny model packed with another template: once for each run."""
    if template not in _packed:
        ran, tar = pack(template=template)
        if ran.status != 0 or tar is None:
            raise Missing(f"the tiny model was not packed: {ran.said()}")
        _packed[template] = tar
    return _packed[template]
