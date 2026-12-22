"""BS-1: `drome tool check` (drome's specs/TOOLS.md, "Checking a tool").

- **The check** is the binary `DROME_BIN` names, the pinned one on the test machine and in CI
  (tools/specs/drome_bin.py). Without it the step fails saying so.
- **A server** is named by its address as `mcp://`. **The image** is started by the check itself,
  with `--image` and `--namespace`, the option of drome's batch fixes-19; a drome whose check does
  not take it yet fails the step, saying that.
- **A rule's line** is `T-<n> pass`, `T-<n> fail ...` or `T-<n> skipped ...`. "Writes no fail"
  also needs a line for each of the 16 rules.
"""
import json
import os
import re
from pathlib import Path

from behave import then, when

from support import data
from support.commands import host
from support.images import Missing, image, namespace

LINE = re.compile(r"^T-(\d+) (pass|fail|skipped)\b.*$", re.M)
RULES = set(range(1, 17))
WAIT = 600


def run(context, *args):
    binary = os.environ.get("DROME_BIN")
    if not binary or not Path(binary).is_file():
        raise Missing(f"drome's tool check was not run: DROME_BIN is {binary!r}, which names no drome "
                      "(on the test machine: export DROME_BIN=$(python3 tools/specs/drome_bin.py))")
    command = [binary, "tool", "check", *args]
    r = host(command, WAIT, containers="--image" in args, cwd=context.world.folder())
    if "--namespace" in args and r.returncode == 2 and not LINE.search(r.stdout):
        usage = (r.stderr or r.stdout).strip()
        if "usage" in usage and "--namespace" not in usage:
            raise Missing("this drome's tool check does not take --namespace, and cannot start an image of the "
                          f"namespace {namespace()}: {usage[-500:]}")
    context.world.note(check=(command[1:], r))


def call(context, tool, arguments, *more):
    """A check that also calls `tool` with `arguments`."""
    path = context.world.folder() / "arguments.json"
    path.write_text(json.dumps(arguments), encoding="utf-8")
    run(context, address(context), "--call", tool, str(path), *more)


def address(context):
    return "mcp://" + context.world.the_server().url.removeprefix("http://")


@when("drome's tool check is run against {what}")
def run_check(context, what):
    w = context.world
    if what == "the server, plainly":
        run(context, address(context))
    elif what == 'the server, calling "validate" with the kind "corpus" and its own artifact as "file"':
        call(context, "validate", {"kind": "corpus"}, "--artifact", "file")
    elif what == 'the server, calling "pretrain" for 4000 steps on a text in the server\'s folder':
        text = w.the_server().place("text.txt", data.texts()[0])
        # The pretraining's shape (part 2): a model small enough for a step to take no time, and
        # 4,000 of them to outlast the check.
        call(context, "pretrain", {"text": [text], "steps": 4000, "layers": 2, "hidden": 64, "heads": 4,
                                   "vocab": 512, "batch": 4, "seq_len": 128})
    elif what == 'the image, in its own namespace, starting "academia serve" itself':
        run(context, "--image", image().ref, "--namespace", namespace(), "--", "academia", "serve")
    else:
        raise NotImplementedError(what)


def said(context):
    """(the check's verdicts by rule, what it wrote)."""
    command, r = context.world.noted("check")
    rules = {}
    for m in LINE.finditer(r.stdout):
        rules.setdefault(int(m.group(1)), []).append((m.group(2), m.group(0)))
    return rules, (f"`drome {' '.join(command)}` exited {r.returncode} and wrote {r.stdout[-2500:]!r} "
                   f"({r.stderr.strip()[-500:]!r})")


@then('the check writes no "fail"')
def writes_no_fail(context):
    rules, wrote = said(context)
    assert set(rules) == RULES, f"the check wrote no line for {sorted(RULES - set(rules))}: {wrote}"
    failed = [line for lines in rules.values() for verdict, line in lines if verdict == "fail"]
    assert not failed, f"the check wrote {failed}: {wrote}"


@then('it writes "pass" for {wanted}')
def writes_pass(context, wanted):
    rules, wrote = said(context)
    bad = {n: [line for _, line in rules.get(n, [])] for n in map(int, re.findall(r"T-(\d+)", wanted))
           if [verdict for verdict, _ in rules.get(n, [])] != ["pass"]}
    assert not bad, f"the check did not write pass for each of {wanted}: {bad}: {wrote}"
