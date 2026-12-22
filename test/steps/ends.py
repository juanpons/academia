"""Part 2: how a call ends when a part of it does (FS-66, FS-68; BS-88 to BS-90), with `test_end`.

- **"It"** is the call just made. Where it declared no tasks and was viewed, how it ends is the
  view's `error`, its class and its message.
- **That the part really ended** is looked for before the end is judged:
  - at its memory limit: the kernel's count of processes killed for want of memory, in the
    container's own cgroup, is higher than before the call;
  - where a process of academia's own, one that trains or lays cases out, was killed: the server
    had started a process since the call was made, a zombie counted, and none of them still runs;
  - where the server failed: the whole error is in what it wrote since the call was made, waited
    for, since it may come after the answer.
- **What is not shown**: how a process ended, in any of them; which process the kernel killed at
  the limit (BS-89), only that it killed one; and that the converter or the quantizer ran at all
  (BS-90). The specs give neither a command that a test could know it by, and with `test_end` the
  quantizer is another program: that the server started some process, it did to train, which
  shows nothing of them. BS-90 judges academia's answer alone. A process that began, ended and was
  collected between two looks, some 10 ms apart (support/containers.py, CloseWatch), would not be
  seen, and would fail the step.
- **"Is read"** judges nothing: the scenario says nothing of that standard error.
"""
import re

from behave import given, then, when

from support import data, logs, phrases
from support.outcomes import check, error_problems

TRACEBACK = "Traceback (most recent call last):"
PROCESS = re.compile(r"(?:training|layout):")
GONE_WAIT = 10


@given("a server, and a chat file of one good example")
def server_and_chat_file(context):
    context.world.a_server()
    chat_file(context)


@given("a chat file of one good example")
def chat_file(context):
    context.world.name("chat", data.lines([data.example(1)]))


def call(context, tool, args):
    context.world.call(tool, args, context.world.the_server())


def call_answer(context, name, n, end):
    context.world.name("cases", data.cases(n))
    call(context, "answer", {"weights": phrases.Named([name], False), "cases": phrases.Named(["cases"], False),
                             "test_end": end})


@when('"answer" with "{name}" and {n:d} cases is called on that server with "test_end" "{end}"')
def answer_on_that_server(context, name, n, end):
    call_answer(context, name, n, end)


@when('"answer" with "{name}" and {n:d} cases is called on it with "test_end" "{end}"')
def answer_on_it(context, name, n, end):
    call_answer(context, name, n, end)


@when('"validate" of that file is called on that server with "test_end" "{end}"')
def validate_ending(context, end):
    call(context, "validate", {"file": phrases.Named(["chat"], False), "kind": "chat", "test_end": end})


def ending(context, cls):
    """The text of the error, of the class `cls`, that the call ended with."""
    w = context.world
    last = w.last()
    if w.viewed is None:
        check(error_problems(last, cls), last)
        return last.text()
    doc = w.viewed.good()
    error = doc.get("error")
    assert doc.get("state") == "failed" and isinstance(error, dict), f"the run was viewed as {w.viewed.said()}"
    assert error.get("class") == cls and isinstance(error.get("message"), str), (
        f"the view's error is {error}, not of the class {cls} with a message")
    return error["message"]


def asked_end(context):
    """What the call's `test_end` was, and what there was before it (World.before_end)."""
    w = context.world
    _, args = w.remake()
    assert w.end is not None and "test_end" in args, "the last call was made with no test_end"
    return args["test_end"], w.end


def killed_process(end, before):
    """What keeps a process of academia's own from being shown to have been started and ended."""
    if not PROCESS.match(end):
        return []
    started = before["watch"].started()
    if not started:
        return [f"the server started no process that {end} could have ended"]
    left = before["watch"].wait_gone(GONE_WAIT)
    return [f"these still run: {[p['command'][:200] for p in left.values()]}"] if left else []


def killed_for_memory(end, before, after):
    """What keeps a process from being shown to have been killed at the memory limit."""
    if not end.endswith(":memory") or before is None:
        return [f"{end} in a container with no memory limit shows nothing"]
    return [] if after > before else [f"the kernel killed no process for want of memory: its count was {before}, "
                                      f"and is {after}"]


@then('it ends with an error of the class "{cls}", its text holding "{text}"')
def ends_holding(context, cls, text):
    end, before = asked_end(context)
    got = ending(context, cls)
    assert text in got, f"its text does not hold {text!r}: {got!r}"
    problems = killed_process(end, before)
    assert not problems, "; ".join(problems)


@then('it ends with an error of the class "{cls}", its reason beginning "{begins}" and naming {wanted}')
def ends_naming(context, cls, begins, wanted):
    end, before = asked_end(context)
    got = ending(context, cls)
    missing = phrases.not_named(got, wanted, context.world.look)
    assert got.startswith(begins) and not missing, f"its reason does not begin {begins!r}, or name {missing}: {got!r}"
    after = context.world.the_server().container.killed_for_memory()
    problems = killed_for_memory(end, before["kills"], after)
    assert not problems, "; ".join(problems)


def written(context):
    return context.world.the_server().log()[asked_end(context)[1]["log"]:]


@then("the server's standard error holds a traceback")
def log_holds_traceback(context):
    got = logs.until(lambda: written(context), lambda text: TRACEBACK in text)
    assert TRACEBACK in got, f"since the call the server wrote no traceback: {got[-1500:]!r}"


@then("the server's standard error is read")
def log_is_read(context):
    written(context)


@then('"validate" of that file on that server answers "{result}"')
def validate_answers(context, result):
    w = context.world
    server = w.the_server()
    got = server.client().call("validate", {"file": server.give(w.one("chat")), "kind": "chat"})
    assert got.good().get("result") == result, f"validate was answered {got.said()}"
