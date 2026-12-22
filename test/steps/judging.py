"""Part 3: `answer` and `validate`, the two calls that judge.

- **"The weights" and "the cases"** are the scenario's: the tiny weights where no step gives
  others, and as many cases as the step says where it gives none.
- **A call "ends"** when its task has, or when it was answered in the call.
- **A line that must not be in the server's standard error** (BS-54, BS-55, BS-98) is looked for 3
  seconds after the step begins: the log may come after the answer. It only grows, so that this
  finds whatever a look at once would have found (support/logs.py).
- **How the completer ended** (BS-107) is not shown from outside: only what academia's answer says
  of it, the class, the text and no answers. A completer of the tiny model lives too briefly to be
  looked for, and the specs do not say how many processes it is.
- **"The reason train gives"** for a bad line of BS-60 is that of train's complaint about the same
  10-line file with the other two lines good: train names one line at a time. `validate`'s line
  is that reason, whole (FS-47; support/outcomes.py, line_problems), and so in BS-61.
- **The items of BS-61** are those part 2's scenarios give `train`: what BS-18 and BS-20 have
  refused for its shape, and the examples of BS-17, BS-19, BS-21, BS-22, BS-99, BS-100 and BS-102.
  One refused for its length (BS-18, BS-48, BS-103) or its layout (BS-101) is refused by no
  shape. Each refused item is given to `train` as well, for its complaint; that the others are
  accepted is their own scenarios'.
- **A number in the form `1.0` or `1e0`** (BS-55) is written into the line as it is.
"""
import json
import re
import time

from behave import given, then, when

from support import data, logs, mcp, phrases, weights
from support.images import image
from support.outcomes import check, complains_of, complaint, complete, error_problems, line_problems

LOADED = "academia answer: model.gguf loaded on"
COMPLETER = "academia-complete"
NOT_AN_EXAMPLE = "not a training example: "
TASK_WAIT = 30
ANSWER_WAIT = 10


# --- the weights and the cases


@given("the tiny weights")
def tiny_weights(context):
    context.world.note(weights=data.packed())


@given("weights packed from the tiny model with a chat template that raises an error on a system message")
def weights_no_system(context):
    context.world.note(weights=data.packed(data.NO_SYSTEM))


@given("a cases artifact of three lines, numbered {a:d}, {b:d} and {c:d}, each a different user message")
def three_cases(context, a, b, c):
    context.world.note(cases=data.lines([data.case(n) for n in (a, b, c)]))


@given("a cases artifact whose cases 1 and 2 hold the same messages with the seeds {a:d} and {b:d}, and whose case 3 "
       "holds other messages")
def seeded_cases(context, a, b):
    same = "What colour is the sky?"
    context.world.note(cases=data.lines([data.case(1, same, seed=a), data.case(2, same, seed=b), data.case(3)]))


@given("a cases artifact of {n:d} cases")
def some_cases(context, n):
    context.world.note(cases=data.cases(n))


def answer(context, weights_, cases, client=None, **kw):
    """One call of `answer`, as it was first answered; `weights_` or `cases` None to leave it out."""
    w = context.world
    server = w.the_server()
    args = {k: server.give(v) for k, v in (("weights", weights_), ("cases", cases)) if v is not None}
    return w.keep((client or server.client()).call("answer", args, **kw))


def answered(context, weights_, cases):
    return answer(context, weights_, cases, timeout=mcp.CALL_WAIT).finish()


def answers(call, n):
    """The answers of a call that completed with `n` of them."""
    got = call.good().get("answers")
    assert isinstance(got, list) and len(got) == n and all(isinstance(a, dict) for a in got), (
        f"it did not complete with {n} answers: {call.said()}")
    return got


@when('the client calls "answer" with the weights and the cases')
def answer_cases(context):
    w = context.world
    answered(context, w.noted("weights"), w.noted("cases"))


@when('the client calls "answer" with the weights and {n:d} cases')
def answer_n(context, n):
    answered(context, context.world.noted("weights"), data.cases(n))


@when('the client calls "answer" with the weights, {n:d} cases and "test_end" "{end}"')
def answer_ending(context, n, end):
    w = context.world
    server = w.the_server()
    w.keep(server.client().run("answer", {"weights": server.give(w.noted("weights")),
                                          "cases": server.give(data.cases(n)), "test_end": end}))


@then("the call completes with {n:d} answers, naming the cases {a:d}, {b:d} and {c:d} in that order")
def answers_naming(context, n, a, b, c):
    got = answers(context.world.last(), n)
    assert [x.get("case") for x in got] == [a, b, c], f"the answers name the cases {[x.get('case') for x in got]}"


@then("the call completes with {n:d} answers")
def completes_with(context, n):
    answers(context.world.last(), n)


@then("each answer is a text")
def each_is_text(context):
    got = context.world.last().good()["answers"]
    assert all(isinstance(a.get("answer"), str) and set(a) == {"case", "answer"} for a in got), f"the answers are {got}"


@then('the result\'s structuredContent holds "{field}" and no other key')
def only_key(context, field):
    got = context.world.last().good()
    assert set(got) == {field}, f"the result's structuredContent holds {sorted(got)}"


@then('the server\'s standard error holds "{text}" exactly once')
def log_holds_once(context, text):
    found = [line for line in context.world.the_server().log().splitlines() if LOADED in line]
    assert len(found) == 1 and text in found[0], f"the server wrote the load line {len(found)} times: {found}"


@then('the server\'s standard error holds no line "{text}"')
def log_holds_none(context, text):
    found = [line for line in logs.settled(context.world.the_server().log).splitlines() if text in line]
    assert not found, f"the server wrote {found}"


# --- greedy, with thinking off (BS-52)


@when('the client calls "answer" with the weights and the cases, twice')
def answer_twice(context):
    w = context.world
    w.note(twice=[answered(context, w.noted("weights"), w.noted("cases")) for _ in range(2)])


@when('the client calls "answer" with case {n:d} and weights packed from the tiny model with a chat template that '
      'raises an error unless enable_thinking is false')
def answer_needs_off(context, n):
    answered(context, data.packed(data.NEEDS_OFF), data.lines([data.case(n)]))


def by_case(call, n=3):
    return {a.get("case"): a.get("answer") for a in answers(call, n)}


@then("the answers to cases {a:d} and {b:d} are equal")
def answers_equal(context, a, b):
    got = by_case(context.world.noted("twice")[0])
    assert set(got) == {1, 2, 3} and isinstance(got[a], str) and got[a] == got[b], f"the answers are {got}"


@then("each answer of the second call equals that of the first")
def calls_equal(context):
    first, second = map(by_case, context.world.noted("twice"))
    assert first == second, f"the answers were {first}, and then {second}"


@then("the last call completes with {n:d} answer")
def last_completes(context, n):
    answers(context.world.last(), n)


# --- as a task (BS-53)

CASE = re.compile(r"case (\d+) of (\d+)")


@when('the client calls "answer" with the weights and {n:d} cases, and asks tasks/get until the task ends')
def answer_as_task(context, n):
    call = answer(context, context.world.noted("weights"), data.cases(n))
    context.world.note(first=call.finish())


@when('the client calls "answer" with the weights and {n:d} cases, and sends tasks/cancel once a status names a case')
def answer_cancelled(context, n):
    call = answer(context, context.world.noted("weights"), data.cases(n))
    context.world.note(second=call)
    assert call.task is not None, f"answer was answered no task: {call.said()}"

    def named():
        assert call.task.get("status") == "working", f"the task ended before it was cancelled: {call.seen[-3:]}"
        return CASE.fullmatch(call.task.get("statusMessage") or "")

    call.until(named, mcp.CALL_WAIT, "a status naming a case")
    sent = time.monotonic()
    call.cancel().ok()
    call.get()
    call.until(lambda: call.task.get("status") != "working", TASK_WAIT, "its end once cancelled")
    server = context.world.the_server()
    while left_of_completer(server) and time.monotonic() < sent + TASK_WAIT:
        time.sleep(0.2)
    context.world.note(took=time.monotonic() - sent, left=left_of_completer(server))


def left_of_completer(server):
    return [p["command"] for p in server.container.processes().values() if COMPLETER in p["command"]]


@when('a client declaring no tasks calls "answer" with the weights and {n:d} cases, and reads the run with "view" '
      'until it ends')
def answer_plainly(context, n):
    w = context.world
    client = w.the_server().client(tasks=False)
    call = answer(context, w.noted("weights"), data.cases(n), client)
    w.note(third=call)
    run_ = call.good().get("run")
    assert run_, f"answer was answered no run: {call.said()}"
    deadline = time.monotonic() + mcp.CALL_WAIT
    while True:
        view = client.call("view", {"run": run_})
        if view.good().get("state") != "working":
            break
        assert time.monotonic() < deadline, f"the run had not ended after {mcp.CALL_WAIT:.0f} s: {view.said()}"
        time.sleep(1)
    w.note(view=view)


@then("the first call is answered with a task within {seconds:d} seconds")
def answered_task(context, seconds):
    call = context.world.noted("first")
    assert call.task is not None and call.first.took <= seconds, (
        f"after {call.first.took:.1f} s it was answered {call.first.said()}")


@then('each of its status messages is "{starting}", or "case" and a number "of {n:d}"')
def status_messages(context, starting, n):
    call = context.world.noted("first")
    got = call.statuses()
    bad = [m for m in got if m != starting and not (
        CASE.fullmatch(m) and int(CASE.fullmatch(m).group(2)) == n and 1 <= int(CASE.fullmatch(m).group(1)) <= n)]
    assert got and not bad, f"its status messages were {got}"


@then("it completes with {n:d} answers")
def first_completes(context, n):
    call = context.world.noted("first")
    assert call.task is not None and call.task.get("status") == "completed", f"its task is {call.task}"
    answers(call, n)


@then('the second task is "{status}" within {seconds:d} seconds')
def second_task(context, status, seconds):
    w = context.world
    call = w.noted("second")
    assert call.task.get("status") == status and w.noted("took") <= seconds + 2, (
        f"{w.noted('took'):.0f} s after tasks/cancel the task is {call.task}")


@then('no "{program}" process is left in the server\'s container')
def no_process_left(context, program):
    assert program == COMPLETER
    assert not context.world.noted("left"), f"these are left: {context.world.noted('left')}"


@then('the third call is answered at once with a "run"')
def third_answered(context):
    call = context.world.noted("third")
    check(complete(call), call)
    assert call.good().get("run") and call.first.took <= ANSWER_WAIT, (
        f"after {call.first.took:.1f} s it was answered {call.said()}")


@then('its "view" ends "{state}", with a result holding {n:d} answers')
def view_ends(context, state, n):
    view = context.world.noted("view")
    got = phrases.at(view.good(), "result.answers")
    assert view.good().get("state") == state and isinstance(got, list) and len(got) == n, (
        f"the view was answered {view.said()}")


# --- weights it cannot load (BS-54)


def refused(context, name, weights_, cases):
    call = answer(context, weights_, cases).finish()
    context.world.note(**{name: call, name + " weights": weights_})


@when('the client calls "answer" with the cases artifact itself as the weights')
def cases_as_weights(context):
    cases = context.world.noted("cases")
    refused(context, "first", cases, cases)


@when('the client calls "answer" with the tiny weights with model.gguf taken out of the tar')
def weights_without_gguf(context):
    refused(context, "second", weights.changed(data.packed(), drop=("model.gguf",)), context.world.noted("cases"))


@when('the client calls "answer" with the tiny weights and no cases')
def no_cases(context):
    refused(context, "third", data.packed(), None)


@then("the first two calls end with a complaint naming that call's weights artifact")
def two_complaints(context):
    w = context.world
    for name in ("first", "second"):
        complains_of(w.noted(name), w.noted(name + " weights"), f"the {name} call's weights")


@then('the {which:w} complaint\'s reason holds "{text}"')
def complaint_reason(context, which, text):
    call = context.world.noted(which)
    reason = complaint(call)["reason"]
    check([] if text in reason else [f"its reason does not hold {text!r}"], call)


@then('the third is a complete result with isError true, of the class "{cls}", naming "{name}"')
def third_refused(context, cls, name):
    call = context.world.noted("third")
    problems = complete(call) + error_problems(call, cls)
    check(problems + ([] if phrases.holds(call.text(), name) else [f"its text does not name {name}"]), call)


@then("the third is no task")
def third_no_task(context):
    call = context.world.noted("third")
    check(complete(call), call)


# --- cases it cannot answer (BS-55)


def bad_cases(which):
    good = data.case
    no_messages = {"case": 5, "item": {"text": "There are no messages."}}

    def seeded(number):
        return json.dumps(good(1, seed=0)).replace('"seed": 0', f'"seed": {number}')

    system = {"case": 1, "item": {"messages": [{"role": "system", "content": data.SYSTEM},
                                               {"role": "user", "content": "What colour is item 1?"}]}}
    return {
        "whose line 2 is not JSON": [good(1), "this line is not JSON", good(3)],
        "whose case 5, on line 2, has an item with no messages": [good(1), no_messages, good(6)],
        "whose lines 1 and 3 both name case 3": [good(3), good(4), good(3, "What colour is another item?")],
        'whose case 1 has the seed "x"': [good(1, seed="x"), good(2)],
        "whose case 1 has the seed 1.0": [seeded("1.0"), good(2)],
        "whose case 1 has the seed 1e0": [seeded("1e0"), good(2)],
        "whose line 1 gives its case as 1.0": [json.dumps(good(1)).replace('"case": 1', '"case": 1.0'), good(2)],
        "that is empty": [],
        "whose case 1 holds a system message": [system, good(2)],
    }[which]


@when('the client calls "answer" with the weights and a cases artifact {which}')
def answer_bad_cases(context, which):
    w = context.world
    w.note(which=which, cases=data.lines(bad_cases(which)))
    answered(context, w.noted("weights"), w.noted("cases"))


@then('the call ends with a complaint naming the cases artifact, its reason beginning "{begins}"')
def complaint_begins(context, begins):
    call = context.world.last()
    reason = complains_of(call, context.world.noted("cases"), "the cases")
    # "line 2" is not how "line 20" begins, nor "line 2, case 5" how "line 2, case 50" does.
    check([] if re.match(re.escape(begins) + r"(?!\w)", reason) else [f"its reason is {reason!r}"], call)


@then("no case is answered")
def no_case_answered(context):
    w = context.world
    call = w.last()
    check(["it holds answers"] if "answers" in call.structured() else [], call)
    named = [s for s in call.statuses() if CASE.search(s)]
    check([f"its statuses name cases: {named}"] if named else [], call)
    if w.noted("which") != "whose case 1 holds a system message":   # FS-44: "for the first eight"
        log_holds_none(context, LOADED)


# --- the device (BS-56 to BS-58)


def device(call, name):
    got = call.meta().get("academia/device")
    assert isinstance(got, dict) and set(got) == {"device", "gpuKind", "threads"}, (
        f"its _meta gives academia/device as {got!r}: {call.said()}")
    assert got["device"] == name, f"academia/device is {got}, not of the device {name}"
    return got


@then('the result\'s "_meta" gives "academia/device" with the device "{name}" and {threads:d} threads')
def device_threads(context, name, threads):
    got = device(context.world.last(), name)
    assert phrases.equal(got["threads"], threads) and got["gpuKind"] is None, f"academia/device is {got}"


@then('the result\'s "_meta" gives "academia/device" with the device "{name}" and the kind "{kind}"')
def device_kind(context, name, kind):
    got = device(context.world.last(), name)
    assert got["gpuKind"] == kind and got["threads"] is None, f"academia/device is {got}"


# --- validate (BS-60 to BS-63)


def validate(context, body, **args):
    """One call of `validate` by the client, which declares tasks: it must end in the call."""
    server = context.world.the_server()
    if body is not None:
        args["file"] = server.give(body)
    return context.world.keep(server.client().call("validate", args))


def verdict(call, *wanted):
    """The `why` of a validate that answered one of `wanted`, and nothing but it."""
    check(complete(call), call)
    got = call.good()
    assert set(got) == {"result", "why"} and got["result"] in wanted and isinstance(got["why"], str), (
        f"it was answered {call.said()}, not {' or '.join(wanted)} with a why")
    return got["why"]


@given('a JSON Lines file of 10 lines, whose line 3 ends with a "user" message, line 6 is not JSON and line 9 has '
       'the role "tool"')
def ten_line_file(context):
    assert len(data.bad_file().splitlines()) == 10 and sorted(data.WRONG) == [3, 6, 9]


@when('the client, declaring tasks, calls "validate" with the file and the kind "{kind}"')
def validate_bad(context, kind):
    context.world.note(first=validate(context, data.bad_file(), kind=kind))


@when('the client, declaring tasks, calls "validate" with the same file without lines 3, 6 and 9, and the kind '
      '"{kind}"')
def validate_good(context, kind):
    context.world.note(second=validate(context, data.good_file(), kind=kind))


@then('the first is a complete result whose structuredContent is "{result}" with a "why" of {n:d} lines')
def first_verdict(context, result, n):
    call = context.world.noted("first")
    why = verdict(call, result)
    assert len(why.splitlines()) == n, f"its why has {len(why.splitlines())} lines: {why!r}"


def train_reason(context, body):
    """The reason of train's complaint about the one artifact of examples `body`."""
    w = context.world
    server = w.the_server()
    call = server.client().run("train", {"model": server.give(data.packed()), "examples": [server.give(body)],
                                         "steps": 2})
    return complains_of(call, body, "the examples")


def same_line(context, line, n, body):
    """`line`, of validate's `why`, is the whole reason of train's complaint about `body`, whose one
    bad example is on line `n`, or is the whole document where `n` is None."""
    problems = line_problems(line, n, train_reason(context, body))
    assert not problems, "; ".join(problems)


@then("the lines name lines 3, 6 and 9, each with the reason train gives for it")
def lines_name(context):
    why = context.world.noted("first").good()["why"].splitlines()
    for line, n in zip(why, sorted(data.WRONG), strict=True):
        same_line(context, line, n, data.lines(data.ten_lines(wrong=(n,))))


@then('the second is a complete result whose structuredContent is "{result}" with a "why"')
def second_verdict(context, result):
    assert verdict(context.world.noted("second"), result).strip(), "its why says nothing"


@then("neither is a task")
def neither_is_task(context):
    for name in ("first", "second"):
        call = context.world.noted(name)
        check(complete(call), call)


def refused_items():
    """What part 2 has train refuse for its shape: (what it is, the line of its bad example, the
    item)."""
    return [("BS-18's, whose last message is from user", None, data.line(data.ends_with_user(9))),
            ("BS-18's, which holds no message from user", None, data.line(data.no_user())),
            ("BS-20's lines", 3,
             data.lines(data.ends_with_user(i) if i == 3 else data.example(i) for i in range(1, 9)))]


def accepted_items():
    return [*[(f"example {i} of pairs", e) for i, e in enumerate(data.pairs(), 1)],
            ("BS-19's lines", data.lines(data.example(i) for i in range(1, 9))),
            ("BS-21's example", data.line(data.one())),
            ("BS-99's example", data.line(data.chat())),
            ("BS-100's lines", data.lines(data.chats())),
            ("BS-102's example", data.line(data.greeted())),
            *[(f"BS-22's example {i}", data.line(data.example(i, system=True))) for i in range(1, 9)]]


@when('the client calls "validate" with the kind "{kind}" on each item part 2\'s scenarios have train refuse for its '
      'shape, and on each they have it accept')
def validate_each(context, kind):
    context.world.note(
        refused=[(what, n, item, validate(context, item, kind=kind)) for what, n, item in refused_items()],
        accepted=[(what, validate(context, item, kind=kind)) for what, item in accepted_items()])


@then('each item train refuses is "{result}", its line holding the reason of train\'s complaint about it')
def refused_alike(context, result):
    for what, n, item, call in context.world.noted("refused"):
        why = verdict(call, result).splitlines()
        assert len(why) == 1, f"for {what} the why is {why}"
        same_line(context, why[0], n, item)


@then('each item train accepts is "{result}"')
def accepted_alike(context, result):
    for _, call in context.world.noted("accepted"):
        verdict(call, result)


FILES = {
    "an empty file": lambda: b"",
    "a file whose byte 40 does not decode as UTF-8": lambda: b"a" * 40 + b"\xff" + b"b" * 40,
    'a file of "---" lines alone': lambda: b"---\n" * 5,
    'a file of two documents divided by "---"': lambda: b"The first document.\n---\nThe second document.\n",
}


@when('the client calls "validate" with the kind "corpus" on {file}')
def validate_corpus(context, file):
    name, _, separator = file.partition(', with the separator "')
    args = {"separator": separator.rstrip('"')} if separator else {}
    context.world.note(verdict=validate(context, FILES[name](), kind="corpus", **args))


@then('the result is "{result}", its why holding "{text}" and naming byte {n:d}')
def verdict_naming(context, result, text, n):
    why = verdict(context.world.noted("verdict"), result)
    assert text in why and re.search(rf"\b{n}\b", why), f"its why is {why!r}"


@then('the result is "{result}", its why holding "{text}"')
def verdict_holding(context, result, text):
    why = verdict(context.world.noted("verdict"), result)
    assert text in why, f"its why is {why!r}"


@then('the result is "{result}"')
def verdict_is(context, result):
    verdict(context.world.noted("verdict"), result)


@given("a chat file of 2 valid examples")
def chat_file(context):
    context.world.note(chat=data.lines([data.example(1), data.example(2)]))


@when('the client calls "validate" with the {arguments}')
def validate_arguments(context, arguments):
    body = context.world.noted("chat")
    body, args = {
        'file and the kind "images"': (body, {"kind": "images"}),
        "file and no kind": (body, {}),
        'file, the kind "chat" and the separator "---"': (body, {"kind": "chat", "separator": "---"}),
        'file, the kind "corpus" and a separator holding a line ending': (body, {"kind": "corpus",
                                                                                 "separator": "--\n--"}),
        'kind "chat" and no file': (None, {"kind": "chat"}),
    }[arguments]
    validate(context, body, **args)


# --- academia validate, the command (BS-64)


@given("a container of the image")
def a_container(context):
    """Each command is run in a container of its own, from the same image."""
    image()


@then('it prints to standard output the 3 lines "validate" gives as its why for that file')
def prints_why(context):
    w = context.world
    w.a_server()
    why = verdict(validate(context, data.bad_file(), kind="chat"), "fail").splitlines()
    ran = w.noted("ran")
    assert len(why) == 3 and ran.out.splitlines() == why, f"the tool's why is {why}: {ran.said()}"


@then("it prints nothing")
def prints_nothing(context):
    ran = context.world.noted("ran")
    assert ran.out == "", ran.said()


@then('it prints a line holding "{text}"')
def prints_line(context, text):
    ran = context.world.noted("ran")
    assert any(text in line for line in ran.out.splitlines()), ran.said()


@then("it writes one line to standard error naming {what}")
def writes_one_line(context, what):
    ran = context.world.noted("ran")
    word = context.world.noted("absent") if what == "that file" else what.strip('"')
    said = [line for line in ran.err.splitlines() if line.strip()]
    assert len(said) == 1 and phrases.holds(said[0], word), (
        f"it does not write one line naming {word}: {ran.said()}")

