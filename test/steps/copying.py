"""Part 1: the files a call names by their paths, copied inside its run (FS-71; BS-84 to BS-86).

- **"Before they are copied"** (BS-84) is shown by the server's own route: right after the call's
  answer, and again 5 seconds later, the server holds none of the files as an artifact, and the
  run still works. A run that took `test_copy_after` and did not wait would by then have copied
  files as small as these. Both looks are over before as many seconds as it gives have passed
  since before the call was sent, or nothing is shown, and the step fails saying so.
- **What is changed before a file is copied** (BS-85, BS-86) is changed before as many seconds as
  `test_copy_after` gives have passed since before the call was sent, which the run's own wait
  cannot begin before. A test too slow for that fails saying so, and shows nothing. Where nothing
  is changed, there is nothing to be in time for, and neither is looked for.
- **A filesystem of 64 MiB** is a tmpfs mounted as the server's `--state` in its container. The
  step asks the system there for its size.
- **A file of 100 MiB** is 8 training examples, one per line, and blank lines to that size.
"""
import os
import time

from behave import given, then, when

from support import data, mcp, outside, phrases
from support.images import Missing
from support.outcomes import check, check_key, error_problems

MIB = 1 << 20
LOOK_AGAIN = 5


# --- answered before the files are copied (BS-84)


@given("the server's folder holds the tiny weights, 8 training examples in one file, 3 cases in one file and a text "
       "file")
def folder_holds_inputs(context):
    w = context.world
    bodies = {"weights.tar": data.packed(), "examples.jsonl": data.lines(data.example(i) for i in range(1, 9)),
              "cases.jsonl": data.cases(3), "text.txt": data.texts()[0]}
    w.note(inputs={name: (w.the_server().place(name, body), body) for name, body in bodies.items()})


INPUTS = {
    "train": ({"model": "weights.tar", "examples": ["examples.jsonl"]}, {"steps": 4}),
    "pretrain": ({"text": ["text.txt"]}, {"steps": 4, "layers": 2, "hidden": 64, "heads": 4, "vocab": 512}),
    "answer": ({"weights": "weights.tar", "cases": "cases.jsonl"}, {}),
}


@when('"{tool}" is called with its inputs as paths and "test_copy_after" {n:d} by a client that declares {tasks}')
def called_by_paths(context, tool, n, tasks):
    w = context.world
    server, inputs = w.the_server(), w.noted("inputs")
    named, args = INPUTS[tool]
    args = {**args, "test_copy_after": n}
    files = []
    for argument, names in named.items():
        files += names if isinstance(names, list) else [names]
        args[argument] = [inputs[x][0] for x in names] if isinstance(names, list) else inputs[names][0]
    client = server.client(tasks={"tasks": True, "no tasks": False}[tasks])
    # A wait longer than the scenario's, and than the run's own, so that a late answer is told from none.
    w.note(sent=time.monotonic(), copy_after=n, files=[inputs[name][1] for name in files])
    w.keep(client.call(tool, args, timeout=n + mcp.WAIT))
    w.note(held=copied(context))


def copied(context):
    """How many of the call's files the server holds as artifacts."""
    w = context.world
    return sum(w.the_server().has(body) for body in w.noted("files"))


def not_copied(context, seconds):
    call, held = context.world.last(), context.world.noted("held")
    check([f"it was answered after {call.first.took:.1f} s"] if call.first.took > seconds else [], call)
    check([f"the server already held {held} of its files as artifacts when it had answered"] if held else [], call)


@then("within {seconds:d} seconds it is answered a task")
def answered_a_task(context, seconds):
    call = context.world.last()
    check([] if call.task is not None else ["it was answered no task"], call)
    not_copied(context, seconds)


@then('within {seconds:d} seconds it is answered a complete result holding a "run" and the state "{state}"')
def answered_a_key(context, seconds, state):
    assert state == "working"
    context.world.note(run=check_key(context.world.last()))
    not_copied(context, seconds)


# --- compared by its path, and read when it is copied (BS-85)


@given("the server's folder holds the tiny weights, and \"{name}\", a file of {n:d} training examples")
def folder_holds_pairs(context, name, n):
    w = context.world
    server = w.the_server()
    first = data.lines(data.example(i) for i in range(1, n + 1))
    w.note(args={"model": server.place("weights.tar", data.packed()), "examples": [server.place(name, first)]},
           first_file=first)


@when('"train" is called for {steps:d} steps with both as paths and "test_copy_after" {n:d}, declaring no tasks')
def train_both_by_paths(context, steps, n):
    w = context.world
    args = {**w.noted("args"), "steps": steps, "test_copy_after": n}
    w.note(args=args, sent=time.monotonic())
    w.note(first=check_key(w.keep(w.the_server().client(tasks=False).call("train", args))))


def in_time(context, seconds, what):
    took = time.monotonic() - context.world.noted("sent")
    if took >= seconds:
        raise Missing(f"{what} only {took:.1f} s after the call was sent, when the run may have copied the file: "
                      "nothing is shown")


@when('"{name}" is replaced with a file of {n:d} training examples, and the same call is sent again while the run '
      'works')
def replaced_and_sent(context, name, n):
    w = context.world
    server, args, run = w.the_server(), w.noted("args"), w.noted("first")
    client = server.client(tasks=False)
    second = data.lines(data.example(i) for i in range(1, n + 1))
    # Whole at once: no copy can hold a part of each.
    server.place("new-" + name, second)
    os.replace(server.files / ("new-" + name), server.files / name)
    held = server.has(w.noted("first_file"))
    in_time(context, args["test_copy_after"], "the file was replaced")
    assert not held, "the server held the first file as an artifact before it was replaced"
    w.note(run=run, second=check_key(w.keep(client.call("train", args))))
    state = client.call("view", {"run": run})
    assert state.good().get("state") == "working", f"the run no longer worked after the second call: {state.said()}"
    w.note(second_file=second)


@then("both calls are answered the same run's key")
def same_key(context):
    w = context.world
    assert w.noted("second") == w.noted("first"), (
        f"the first call was answered the run {w.noted('first')}, and the second {w.noted('second')}")


@then('the view\'s result has an "academia.json" that gives "{field}" {n:d}')
def view_gives(context, field, n):
    w = context.world
    got = w.noted("view")
    assert got.good().get("state") == "completed", f"the run was answered {got.said()}"
    value = phrases.at(got.good(), f"result.academia.{field}")
    assert phrases.equal(value, n), f"its academia.json gives {field} as {value!r}, not {n}: {got.said()}"
    assert w.the_server().has(w.noted("second_file")), "the server holds no copy of the second file"


# --- a file that cannot be copied (BS-86)


def size_of(server):
    """How many MiB the filesystem of the server's `--state` folder holds."""
    ran = server.container.inside(["stat", "-f", "-c", "%S %b", server.folders.inside(server.state)])
    cols = ran.out.split()
    if ran.status != 0 or len(cols) != 2 or not all(c.isdigit() for c in cols):
        raise Missing(f"the size of the filesystem of --state could not be read: {ran.said()}")
    return int(cols[0]) * int(cols[1]) / MIB


FILES = {
    "a file of 8 training examples": lambda: data.lines(data.example(i) for i in range(1, 9)),
    "a file of 100 MiB": lambda: data.filled(100 * MIB),
}


@given('{server}, whose folder holds "{name}", {file}')
def server_whose_folder_holds(context, server, name, file):
    w = context.world
    if server == 'a server whose "--state" folder is a filesystem of 64 MiB':
        size = size_of(w.endpoint(state=64))
        assert size == 64, f"the server's --state is on a filesystem of {size} MiB, not 64"
    elif server == "a server":
        w.a_server()
    else:
        raise NotImplementedError(server)
    body = FILES[file]()
    w.note(late=w.the_server().place(name, body), late_file=body)


@when('"train" is called with the tiny weights sent as an artifact, "examples" as the path "{name}" and '
      '"test_copy_after" {n:d}, declaring tasks, and {meanwhile} before it is copied')
def train_late(context, name, n, meanwhile):
    w = context.world
    server = w.the_server()
    file = server.files / name
    args = {"model": server.give(data.packed()), "examples": [w.noted("late")], "steps": 4, "test_copy_after": n}
    w.note(outside=outside.lay(server), sent=time.monotonic())
    call = w.keep(server.client().call("train", args))
    if meanwhile == "it is deleted":
        file.unlink()
    elif meanwhile == "it is replaced by a link to a file outside the folder":
        # Relative, so that it leads to the same file on the host and in the container.
        link = file.with_name("link")
        os.symlink("../x", link)
        os.replace(link, file)
        assert (server.parent / "x").samefile(file), f"{file} does not lead to the file outside the folder"
    elif meanwhile != "nothing is changed":
        raise NotImplementedError(meanwhile)
    if meanwhile != "nothing is changed":
        held = server.has(w.noted("late_file"))
        in_time(context, n, "the file was changed, or looked for,")
        assert not held, f"the server held {name} as an artifact before its run had waited {n} s"
    if call.task is not None:
        call.finish()


@then("the call is answered a task")
def is_answered_a_task(context):
    call = context.world.last()
    check([] if call.task is not None and call.first.result.get("resultType") == "task"
          else ["it was answered no task"], call)


@then('the task ends with an error of the class "{cls}" naming "{name}"')
def task_ends(context, cls, name):
    call = context.world.last()
    problems = [] if call.task is not None and call.task.get("status") != "working" else ["its task has not ended"]
    check(problems + error_problems(call, cls), call)
    check([] if phrases.holds(call.text(), name) else [f"its text does not name {name}"], call)
    assert not context.world.the_server().has(context.world.noted("late_file")), f"the server holds a copy of {name}"


# --- still working (BS-4, BS-84)


def state(context):
    """What the run's task, or its view, says of it."""
    w = context.world
    call = w.last()
    if call.task is not None:
        # A task may be told as working after its end, until it has shown each step at which a
        # checkpoint is due. None of BS-84's calls has one, and BS-4's declare no tasks.
        return call.get().get("status")
    return w.the_server().client(tasks=False).call("view", {"run": w.noted("run")}).good().get("state")


@then("the run is still working after the answer")
def still_working(context):
    w = context.world
    got = state(context)
    assert got == "working", f"after its answer the run is {got}, not working"
    if "copy_after" in w.notes:
        time.sleep(LOOK_AGAIN)
        held, got = copied(context), state(context)
        in_time(context, w.noted("copy_after"), "the server was looked at again")
        assert not held and got == "working", (
            f"{LOOK_AGAIN} s after its answer the run is {got}, and the server holds {held} of its files as "
            f"artifacts, before the run had waited {w.noted('copy_after')} s")
