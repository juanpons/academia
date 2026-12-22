"""The tool `validate` of `academia serve` (FS-47 to FS-49), a call that judges (TOOLS.md, T-17), and
the command `academia validate` (FS-50): they name every example `train` would refuse by its
shape, and the text item `pretrain` would refuse, with their own reasons. They judge with the
functions train and pretrain call, so the two cannot drift apart, and need no model: what a base's
chat template makes of an example, and its length, stay train's.

    academia validate --kind chat|corpus [--separator LINE] FILE

The command exits 0 when nothing is wrong, printing nothing; 1 after the lines of the tool's
`why`; and 3, with one line on standard error, for a command it cannot run or a file it cannot
open: a bad file (1) is told from one that could not be judged (3)."""
import argparse
import re
import sys

from academia import examples as ex
from academia import ending, pretrain, tool

KINDS = ("chat", "corpus")
BAD, ERROR = 1, 3
NO_DOCUMENT = "no document: every line is white space or the separator"


def add_arguments(p):
    """The tool's options, which the command takes as well."""
    p.add_argument("--kind", choices=KINDS, default=None,
                   help="what the file is: chat, training examples as train reads them, or corpus, text as "
                        "pretrain reads it")
    p.add_argument("--separator", default=None, metavar="LINE",
                   help="with the kind corpus alone: the line between documents, as pretrain takes it")


def add_tool_arguments(p):
    """The options of the tool, which are the command's and one for tests."""
    add_arguments(p)
    ending.add_argument(p, "server")


def problem(args):
    """Why a file cannot be judged by these options, or None; it begins with the option's name
    (FS-49)."""
    if args.separator is not None and args.kind != "corpus":
        return "separator: taken only with the kind corpus, as the line between its documents"
    if args.separator is not None and ("\n" in args.separator or "\r" in args.separator):
        return "separator: it is one line, holding no line ending"
    return None


# --- the judgement


def chat(path):
    """(each reason train would complain of the item at `path` for, in file order; how many
    examples it holds)."""
    with open(path, "rb") as f:
        judged = ex.judged(f.read())
    return [why for _, _, why in judged if why], len(judged)


def corpus(path, separator):
    """pretrain's complaint about the item at `path`, as one line, or none."""
    why = pretrain.text_problem(path)
    if why:
        return [f"not a text item: {why}"]
    if separator is not None:
        with open(path, encoding="utf-8", newline="") as f:
            if next(pretrain.split(f, separator), None) is None:
                return [NO_DOCUMENT]
    return []


def judge(path, kind, separator):
    """The file's judgement, as T-17 has it: {"result", "why"}."""
    if kind == "chat":
        bad, n = chat(path)
        good = f"no example is refused by its shape, of {n} read"
    else:
        bad, good = corpus(path, separator), "the text item is not refused"
    if bad:
        return {"result": "fail", "why": "\n".join(bad)}
    return {"result": "pass", "why": good}


def validate(args, file, call):
    """One call of the tool: the result's `structuredContent`."""
    return judge(call.path(tool.artifact_of(file)), args.kind, args.separator)


# --- the command


class Unreadable(Exception):
    """A command that cannot be run as given: its message names the option first."""


class Parser(argparse.ArgumentParser):
    """A parser that raises what argparse would exit 2 on."""

    def error(self, message):
        m = re.match(r"unrecognized arguments: (.*)", message, re.S)
        if m:
            raise Unreadable(f"{m.group(1)}: not taken")
        m = re.match(r"argument ([^:]+?): (.*)", message, re.S)
        raise Unreadable(f"{m.group(1)}: {m.group(2)}" if m else message)


def parsed(argv):
    p = Parser(prog="academia validate", allow_abbrev=False,
               description="Name every example academia's train, or the text item its pretrain, would refuse.")
    add_arguments(p)
    p.add_argument("file", nargs="?", default=None, metavar="FILE")
    args = p.parse_args(pretrain.joined(argv))
    if args.kind is None:
        raise Unreadable(f"--kind: missing: give --kind {' or --kind '.join(KINDS)}")
    why = problem(args)
    if why:
        raise Unreadable("--" + why)
    if args.file is None:
        raise Unreadable("FILE: missing: name the file to judge")
    return args


def main(argv):
    try:
        args = parsed(argv)
        try:
            got = judge(args.file, args.kind, args.separator)
        except OSError as e:
            raise Unreadable(f"{args.file}: it cannot be opened: {e.strerror or e}") from None
    except Unreadable as e:
        # One line, whatever the argument it names holds.
        print("academia validate: " + " ".join(str(e).split()), file=sys.stderr, flush=True)
        return ERROR
    if got["result"] == "pass":
        return 0
    print(got["why"])
    return BAD
