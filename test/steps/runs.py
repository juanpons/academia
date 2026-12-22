"""Part 1: a long run for a client that declares no tasks, read with `view` and stopped with
`cancel` by its key (FS-4 to FS-7, FS-10).

- **Every call of `train`** here is on the tiny weights and the 8 examples of "pairs".
- **"Working"** is asked of `view`, once, after the answer.
- **"At once"** (BS-5) is the first `view` after the call's answer; FS-5 has its status name a
  step, so the run is viewed until it does, and it must still be working then, and not have
  shown another state on the way.
- **A run's process** is what the server starts for it, found from the host
  (support/containers.py, Watch): a run counts as working, before it is cancelled, once its
  process has appeared. One training process is one process the server itself started.
- **What the server wrote after the first cancel** is its standard error past what it had
  written when the cancel was sent. The line is waited for; "no line" is read 3 seconds after
  the run's processes have ended.
"""
import re
import time

from behave import given, then, when

from support import data, mcp, phrases
from support.outcomes import check_key

ANSWER_WAIT = 10
ENDED = ("completed", "failed", "cancelled")
PROCESS_WAIT = 120
STEP = re.compile("step [0-9]+")
LOG_WAIT = 10
SETTLE = 3


def plain(context):
    """The client that declares no tasks."""
    return context.world.the_server().client(tasks=False)


def arguments(context, steps, examples=None):
    server = context.world.the_server()
    return {"model": server.give(data.packed()), "examples": server.give(examples or data.pairs()), "steps": steps}


def call(client, tool, args):
    """A call that is answered at once, or fails."""
    return client.call(tool, args, timeout=ANSWER_WAIT)


def train(context, steps, examples=None, client=None):
    """A run of `train`, answered with its key: the key."""
    got = context.world.keep(call(client or plain(context), "train", arguments(context, steps, examples)))
    return check_key(got)


def view(context, run):
    return call(plain(context), "view", {"run": run})


def state(got, *wanted):
    """The structured content of a view or a cancel, whose state is one of `wanted`."""
    doc = got.good()
    assert doc.get("state") in wanted, f"its state is {doc.get('state')!r}, not {' or '.join(wanted)}: {got.said()}"
    return doc


def view_ended(context, run, wait=mcp.CALL_WAIT):
    deadline = time.monotonic() + wait
    while True:
        got = view(context, run)
        if got.good().get("state") in ENDED:
            return got
        assert time.monotonic() < deadline, f"the run {run} had not ended after {wait:.0f} s: {got.said()}"
        time.sleep(1)


def wait_process(watch):
    """Until a run's process has appeared."""
    deadline = time.monotonic() + PROCESS_WAIT
    while not watch.started():
        assert time.monotonic() < deadline, f"the run started no process within {PROCESS_WAIT} s"
        time.sleep(0.1)


# --- the key (BS-4, BS-11)


@when('"train" is called on the tiny model for {steps:d} steps by a client {of} that declares no tasks')
def train_by(context, steps, of):
    w = context.world
    client = w.the_server().client(of.rsplit(" ", 1)[1], tasks=False)
    args = arguments(context, steps)
    if client.revision == mcp.OLDER:
        client.open().ok()
    # A longer wait than the 10 seconds, so that a late answer is told from none.
    w.keep(client.call("train", args))


@then('within {seconds:d} seconds it is answered a complete result holding a "run", the state "{state}" and a '
      '"status"')
def answered_key_within(context, seconds, state):
    got = context.world.last()
    context.world.note(run=check_key(got))
    assert got.first.took <= seconds, f"the call was answered after {got.first.took:.1f} s"


@when('a client of the revision 2025-06-18 initializes, lists the tools, calls "validate" with a chat file of one '
      'good example, and calls "train" on the tiny model for {steps:d} steps')
def older_client(context, steps):
    w = context.world
    server = w.the_server()
    client = server.client(mcp.OLDER)
    opened = client.open()
    w.note(opened=opened)
    opened.ok()
    w.note(tools=client.tools())
    w.note(validated=client.call("validate", {"kind": "chat", "file": server.give(data.line(data.example(1)))}))
    w.keep(client.call("train", arguments(context, steps)))


@then('the initialize is answered "{version}"')
def initialize_answered(context, version):
    opened = context.world.noted("opened")
    assert opened.ok().get("protocolVersion") == version, f"the initialize was answered {opened.said()}"


@then('"validate" answers "{result}"')
def validate_answers(context, result):
    got = context.world.noted("validated")
    assert got.good().get("result") == result, f"validate was answered {got.said()}"


@then('"train" is answered a complete result holding a "run", the state "{state}" and a "status"')
def train_answered_key(context, state):
    check_key(context.world.last())


# --- view (BS-5)


@given('a run of "train" on the tiny model for {steps:d} steps, answered with its key')
def a_run(context, steps):
    context.world.note(run=train(context, steps))


@when("the run is viewed at once, and again once it has ended")
def viewed_twice(context):
    run = context.world.noted("run")
    first = view(context, run)
    deadline = time.monotonic() + PROCESS_WAIT
    while (first.good().get("state") == "working" and not STEP.search(str(first.good().get("status")))
           and time.monotonic() < deadline):
        time.sleep(0.2)
        first = view(context, run)
    context.world.note(first=first, second=view_ended(context, run))


@when('a run of "train" one of whose examples is no chat example is viewed once it has ended')
def viewed_failed(context):
    odd = data.line({"text": "This is no chat example."})
    run = train(context, 4, [*data.pairs(), odd])
    context.world.note(third=view_ended(context, run), odd=mcp.digest_of(odd))


@when('the key "{key}" is viewed')
def key_viewed(context, key):
    context.world.note(last=view(context, key))


@then('the first view answers "{want}" with a status naming a step')
def first_view(context, want):
    doc = state(context.world.noted("first"), want)
    assert doc.get("run") == context.world.noted("run"), f"it names another run: {doc}"
    assert STEP.search(str(doc.get("status"))), f"its status names no step: {doc}"


@then('the second answers "{want}", its result naming the weights artifact')
def second_view(context, want):
    got = context.world.noted("second")
    doc = state(got, want)
    assert doc.get("run") == context.world.noted("run"), f"it names another run: {got.said()}"
    mcp.hex_of(phrases.at(doc, "result.weights"), "the view's result at `weights`")


@then('the third answers "{want}" with an error holding a message, the class "{cls}" and the complaint about that '
      'example\'s artifact')
def third_view(context, want, cls):
    got = context.world.noted("third")
    error = state(got, want).get("error")
    assert isinstance(error, dict) and isinstance(error.get("message"), str) and error["message"], (
        f"its error holds no message: {got.said()}")
    assert error.get("class") == cls, f"its error's class is {error.get('class')!r}, not {cls}: {got.said()}"
    complaint = error.get("complaint")
    assert (isinstance(complaint, dict) and complaint.get("artifact") == context.world.noted("odd")
            and isinstance(complaint.get("reason"), str) and complaint["reason"]), (
        f"its error holds no complaint about {context.world.noted('odd')}: {got.said()}")


@then('the last is an error result naming "{key}"')
def last_view(context, key):
    got = context.world.noted("last")
    assert got.answer().get("isError") is True and key in got.text(), f"it was answered {got.said()}"


# --- cancel (BS-6)


@given('a run of "train" on the tiny model for {steps:d} steps, answered with its key and working')
def a_working_run(context, steps):
    w = context.world
    watch = w.watch()
    run = train(context, steps)
    w.note(working=run, processes=watch)
    wait_process(watch)
    state(view(context, run), "working")


@given('a run of "train" on the tiny model for {steps:d} steps that has completed')
def a_completed_run(context, steps):
    run = train(context, steps)
    state(view_ended(context, run), "completed")
    context.world.note(completed=run)


def cancel(context, run):
    return call(plain(context), "cancel", {"run": run})


@when("the working run is cancelled, viewed, and cancelled again")
def cancelled_twice(context):
    w = context.world
    run, watch = w.noted("working"), w.noted("processes")
    state(view(context, run), "working")
    w.note(before=len(w.the_server().log()))
    sent = time.monotonic()
    first = cancel(context, run)
    left = watch.wait_gone(ANSWER_WAIT)
    w.note(first=first, left=left, took=time.monotonic() - sent, viewed=view(context, run),
           second=cancel(context, run))


@when("the completed run is cancelled")
def completed_cancelled(context):
    context.world.note(of_completed=cancel(context, context.world.noted("completed")))


@then('the first cancel answers "{want}", and the training process has ended within {seconds:d} seconds')
def first_cancel(context, want, seconds):
    w = context.world
    state(w.noted("first"), want)
    assert not w.noted("left"), (f"{seconds} s after the cancel these processes still run: "
                                 f"{[p['command'][:200] for p in w.noted('left').values()]}")
    # The answer to the cancel and the end of the processes, together.
    assert w.noted("took") <= seconds + 1, f"the processes had ended only after {w.noted('took'):.1f} s"


@then('the view answers "{viewed}", and the second cancel answers "{second}"')
def view_and_second_cancel(context, viewed, second):
    state(context.world.noted("viewed"), viewed)
    state(context.world.noted("second"), second)


@then('the cancel of the completed run answers "{want}", and its result is still read by view')
def cancel_of_completed(context, want):
    w = context.world
    state(w.noted("of_completed"), want)
    got = view(context, w.noted("completed"))
    mcp.hex_of(phrases.at(state(got, "completed"), "result.weights"), "the view's result at `weights`")


def written_since(context):
    return context.world.the_server().log()[context.world.noted("before"):].splitlines()


@then('a line the server wrote to its standard error after the first cancel holds "{word}" and the run\'s key')
def line_after_cancel(context, word):
    run = context.world.noted("working")
    deadline = time.monotonic() + LOG_WAIT
    while not any(word in line and run in line for line in written_since(context)):
        assert time.monotonic() < deadline, f"no line holds {word} and {run}: it wrote {written_since(context)[-20:]}"
        time.sleep(0.2)


@then('no line it wrote after the first cancel holds "{word}"')
def no_line_after_cancel(context, word):
    time.sleep(SETTLE)
    found = [line for line in written_since(context) if word in line]
    assert not found, f"the server wrote {found[:5]}"


# --- the same call again (BS-7)


@when('"train" is called on the tiny model for {steps:d} steps, declaring no tasks')
def train_plainly(context, steps):
    w = context.world
    args = arguments(context, steps)
    w.note(args=args, processes=w.watch())
    w.note(first=check_key(call(plain(context), "train", args)))


@when("the same call is sent again while the run works")
def sent_again(context):
    w = context.world
    wait_process(w.noted("processes"))
    state(view(context, w.noted("first")), "working")
    w.note(second=check_key(call(plain(context), "train", w.noted("args"))))
    # Time for a second run's process to appear, if there is one, while the first still works.
    time.sleep(SETTLE)
    state(view(context, w.noted("first")), "working")


@when("the run is cancelled, and the same call is sent a third time")
def cancelled_and_sent(context):
    w = context.world
    w.note(started=w.noted("processes").started())
    state(cancel(context, w.noted("first")), "cancelled")
    w.note(third=check_key(call(plain(context), "train", w.noted("args"))))


@then("the second answer holds the first run's key")
def second_is_first(context):
    w = context.world
    assert w.noted("second") == w.noted("first"), f"its run is {w.noted('second')}, not {w.noted('first')}"


@then("one training process ran before the cancel")
def one_process(context):
    started = context.world.noted("started")
    assert len(started) == 1, f"the server started {[p['command'][:200] for p in started.values()]}"


@then("the third answer holds another key")
def third_is_another(context):
    w = context.world
    assert w.noted("third") != w.noted("first"), f"its run is the first's, {w.noted('first')}"

