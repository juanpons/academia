"""The tiny model's tokens, counted with the standard library alone, from its tokenizer.json: a
byte-level BPE with the special tokens matched first. It is how a test makes an example of 600
tokens, and knows how many tokens a sequence has. The tiny model's template lays each message out
as `<|im_start|><role>`, its content and `<|im_end|>`.

A sequence (FS-67) is an answer and its prompt, each made into tokens on its own. For most texts
that gives as many tokens as the two do joined. It does not for an answer that begins with two
spaces, which are one token alone, and another number of them after the line ending that ends the
prompt. The examples that show "each on its own" begin so.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

TINY = Path(__file__).resolve().parents[1] / "fixtures" / "tiny-llama"
# GPT-2's pattern, as the ByteLevel pre-tokenizer uses it, in Python's re: a letter is [^\W\d_],
# and an underscore is punctuation.
PIECE = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+""")


def byte_characters():
    """The printable character that stands for each byte."""
    out = {b: chr(b) for b in [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]}
    for n, b in enumerate([b for b in range(256) if b not in out]):
        out[b] = chr(256 + n)
    return out


BYTES = byte_characters()


class Tokenizer:
    def __init__(self, doc):
        self.ids = dict(doc["model"]["vocab"])
        merges = [m.split(" ") if isinstance(m, str) else m for m in doc["model"]["merges"]]
        self.ranks = {tuple(m): i for i, m in enumerate(merges)}
        self.special = {t["content"]: t["id"] for t in doc["added_tokens"]}

    def merged(self, piece):
        parts = list(piece)
        none = len(self.ranks)
        while len(parts) > 1:
            rank, i = min((self.ranks.get(pair, none), i) for i, pair in enumerate(zip(parts, parts[1:])))
            if rank == none:
                break
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return parts

    def encode(self, text):
        out = []
        for part in re.split("(" + "|".join(map(re.escape, self.special)) + ")", text):
            if part in self.special:
                out.append(self.special[part])
                continue
            for piece in PIECE.findall(part):
                out += [self.ids[p] for p in self.merged([BYTES[b] for b in piece.encode("utf-8")])]
        return out


@lru_cache(1)
def tiny():
    return Tokenizer(json.loads((TINY / "tokenizer.json").read_text(encoding="utf-8")))


def laid_out(messages):
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)


def answers(messages):
    """The numbers of the messages that are answers: from the assistant, after one from a user."""
    return [i for i, m in enumerate(messages)
            if m["role"] == "assistant" and any(x["role"] == "user" for x in messages[:i])]


def parts(messages, i):
    """(the prompt, what follows it) of the answer `i`, in the tiny model's template."""
    prompt = laid_out(messages[:i]) + "<|im_start|>assistant\n"
    return prompt, laid_out(messages[:i + 1])[len(prompt):]


def sequence(messages, i):
    """(all its tokens, those learnt) of the sequence of the answer `i`, in the tiny model's
    template."""
    prompt, learnt = (len(tiny().encode(part)) for part in parts(messages, i))
    return prompt + learnt, learnt


def only(messages):
    """How many tokens the one sequence of an example of one answer has."""
    (i,) = answers(messages)
    return sequence(messages, i)[0]
