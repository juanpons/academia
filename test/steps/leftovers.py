"""Part 2: what a server that starts removes of those that ended, and what it keeps (FS-70; BS-91 to
BS-97).

- **What is whole, and what a killed server left**, its lock's file among it, is support/left.py's:
  all there is in the folders after the kill, at any depth, that was not there before the first
  server started, and is not whole or a folder of what is. All of that must be gone once the next
  server answers (BS-91, BS-97). Nothing is assumed of its names. That there was a lock's file is
  not shown: where there was none, none is left. What a lock is for, BS-92 and BS-93 show.
- **A run is stalled at step n** once its task has shown the step before, at which a checkpoint is
  due, and, 5 seconds later, still shows that step and works, its checkpoint there. A run that
  went on would by then have shown a later step, or ended. A step of the tiny model takes well
  under a second. In BS-92 the run of 4000 steps shares the checkpoint (FS-25), which is there
  whatever the stalled run wrote: it is no proof of the stall there, and the steps shown are.
- **The stalled run's own scratch folder**, in BS-91, BS-92, BS-93, BS-96 and BS-97, is each folder
  under `ACADEMIA_WORK` or `/work`, at any depth, that came after its call and that every look in
  those 5 seconds has found, the same folder; of those, the ones nearest the top. So a server may
  keep one folder of its own and make each run's within it. Where that one, too, came after the
  call, it is taken. In BS-92, what the run of 4000 steps makes meanwhile in its own folder lies
  deeper, and is not taken. BS-95's is what `academia pack` made at the top of a fresh folder.
- **A partial file** is a new file anywhere in the `--state` folder, in temporary folders too, that
  holds the first bytes of the artifact: one or more, and no more than were sent. Its name, and
  what other files there are, do not matter. The PUT's connection stays open.
- **A run is working on its steps** once its task has shown one. A task may be told as working
  after its run has ended, until each status has been shown. So the run of 4000 steps, and in
  BS-92 the stalled one, is also held to its own training process, which the server itself
  started for its call: it must still run once the second server answers.
- **Killed with SIGKILL**: what ran is listed first, and each of it is shown to have ended
  (support/containers.py). Where a server's own process alone is killed, its training process,
  the one it started itself, is shown to run still, 3 seconds later and when the next server has
  answered; and once that one is killed, what it started has ended too.
- **What cannot be read yet**, since a server made it after the folders were handed to the test's
  user, is handed over and looked at again.
- **"Answers requests"** is the line the server writes then, and an answer to a request after it.
- **A mount point** is an empty folder bound over a folder of the scratch folder; the container's
  own list of mounts is asked for it. It is "that folder", which the standard error must name by its
  whole path; what BS-96 calls "that scratch folder" is the one it lies in. Its server is ended
  before the next one starts.
"""
import os
import random
import re
import time

from behave import given, then, when

from support import data, left, logs, mcp, phrases, weights
from support.containers import bind, own, own_processes, running, tmpfs, wait_ended
from support.images import Missing, image
from support.servers import SERVED, Endpoint, Folders, Started

STEP = re.compile(r"step (\d+) of (\d+)\b")
STALL_WAIT = 300
STALL_SEEN = 5
OUTLIVES_WAIT = 3
ENDS_WAIT = 10
PUT_SIZE = 8 << 20
PARTIAL_WAIT = 20
READ_WAIT = 20
PACK_WAIT = 120


# --- servers, and their folders


@given('"shared", a "--state", a "--files" and an "ACADEMIA_WORK" folder, each fresh, for servers started in turn')
def shared(context):
    fresh(context)


def fresh(context):
    """Folders that servers will share, and what they hold before any has started."""
    folders = Folders(context.world.folder())
    context.world.note(shared=folders, before_all=left.everything(folders.top))
    return folders


def read(folders):
    """What servers wrote in the folders, handed to the test's user."""
    own([folders.state, folders.files, folders.work])


def look(folder, get):
    """`get()`, once all it reads in `folder`, where servers write, may be read."""
    deadline = time.monotonic() + READ_WAIT
    while True:
        own([folder])
        try:
            return get()
        except PermissionError as e:
            if time.monotonic() > deadline:
                raise Missing(f"what servers wrote could not be read within {READ_WAIT} s: {e}") from None
            time.sleep(0.2)


def work_folders(server):
    return look(server.work, lambda: left.folders(server.work))


def children(server):
    """The processes the server has started itself, and that still run. It is its container's
    first process: one that is not (BS-93) is told by containers.own_processes."""
    first = server.container.init()
    return {k: p for k, p in server.container.processes().items() if p["parent"] == first}


def still_runs(process, what, call):
    """Fails where a run's own process has ended, whatever its task still says."""
    assert process and running(process) == process, (
        f"{what} no longer has its training process, so it has ended, or was ended, and nothing is shown: it was "
        f"{list(process.values())}, and the task says {call.said()}")


def start(context, **options):
    w = context.world
    server = w.endpoint(folders=w.noted("shared"), work=True, **options)
    answers(server)
    return server


def answers(server):
    server.client().ask("server/discover").ok()


def step_of(call):
    """(the step the task's status names or None, the status)."""
    said = (call.task or {}).get("statusMessage") or ""
    m = STEP.search(said)
    return (int(m.group(1)) if m else None), said


def stall(context, given, n):
    """The fine-tune called, and shown to be stalled at step `n`, as the module says."""
    w = context.world
    server = w.the_server()
    tool, args = w.defined["the fine-tune"]
    args, _ = phrases.with_given(args, given)
    due = n - 1
    assert (args["test_stall_at_step"], args["step_timeout"]) == (n, 0) and due % args["checkpoint_every"] == 0
    before, others = work_folders(server), children(server)
    call = w.keep(server.client().call(tool, w.wired(args, server)))
    assert call.task is not None, f"the fine-tune was answered no task: {call.said()}"

    def shown():
        assert call.task.get("status") == "working", f"the run ended before step {n}: {call.said()}"
        return step_of(call)[0] is not None and step_of(call)[0] >= due

    call.until(shown, STALL_WAIT, f"step {due}")
    until = time.monotonic() + STALL_SEEN
    looks = []
    while True:
        assert shown() and step_of(call)[0] == due, f"the run was not stalled at step {n}: it showed {call.seen}"
        looks.append(work_folders(server))
        if time.monotonic() > until and len(looks) > 1:
            break
        call.pause()
        call.get()
    own([server.state])
    assert left.whole(server.state)["checkpoint"], f"a run stalled at step {n} has no checkpoint of step {due}"
    scratch = left.run_folders(before, looks)
    assert scratch, f"the stalled run has no folder under {server.work}"
    w.note(stalled=call, scratch=scratch,
           stalled_process={k: p for k, p in children(server).items() if k not in others})


@given('a first server of "shared", on which the fine-tune has ended well')
def first_ended_well(context):
    w = context.world
    w.note(first=start(context))
    tool, args = w.defined["the fine-tune"]
    call = w.call(tool, args, w.the_server())
    mcp.hex_of(call.good().get("weights"), "the result at `weights`")


@given("on it the fine-tune with {given} is stalled at step {n:d}")
def on_it_stalled(context, given, n):
    stall(context, given, n)


@given('a first server of "shared", on which "{tool}" with {given} is working on {steps:d} steps')
def first_working(context, tool, given, steps):
    w = context.world
    server = start(context)
    args, _ = phrases.with_given({"steps": steps}, given)
    others = children(server)
    call = w.keep(server.client().call(tool, w.wired(args, server)))
    assert call.task is not None, f"{tool} was answered no task: {call.said()}"
    w.note(first=server, long=call, steps=steps)
    call.until(lambda: step_of(call)[0] is not None or call.task.get("status") != "working", STALL_WAIT, "a step")
    # Before the stalled run's call, so that its process is none of these.
    w.note(long_process={k: p for k, p in children(server).items() if k not in others})
    still_working(context, steps)


# --- a PUT of which half is sent


@given("half the bytes of an artifact have been sent to it by a PUT, and its partial file is there")
def half_sent(context):
    w = context.world
    server, folders = w.the_server(), w.noted("shared")
    before = look(folders.state, lambda: left.everything(folders.state))
    body = random.Random(5).randbytes(PUT_SIZE)
    sending = mcp.Sending(server.route(mcp.digest_of(body)[7:]), body)
    w.at_close.insert(0, sending.close)
    sending.send(PUT_SIZE // 2)
    deadline = time.monotonic() + PARTIAL_WAIT
    while True:
        found = look(folders.state, lambda: left.holding(left.everything(folders.state) - before, body, PUT_SIZE // 2))
        if found or time.monotonic() > deadline:
            break
        time.sleep(0.2)
    assert found, (f"{PARTIAL_WAIT} s after half of its bytes were sent, no new file in the --state folder holds the "
                   "first of the artifact's bytes")
    assert not server.has(body), "the server holds the artifact of which half was sent"
    w.note(sending=sending, partial=found, sent=body)


@when("the rest of those bytes are sent")
def rest_sent(context):
    w = context.world
    w.note(answered=w.noted("sending").finish())


@then("the PUT is answered {status:d}")
def put_answered(context, status):
    w = context.world
    assert w.noted("answered") == status, f"the PUT was answered {w.noted('answered')}"
    assert w.noted("first").has(w.noted("sent")), "the server does not hold the artifact"


# --- the first server killed, and a second started (BS-91)


@given('every whole artifact, file under "out/" and checkpoint of "shared" is noted')
def whole_noted(context):
    w = context.world
    folders = w.noted("shared")
    read(folders)
    found = left.whole(folders.state, folders.files / "out")
    missing = [kind for kind, paths in found.items() if not paths]
    assert not missing, f"the shared folders hold no whole {' and no '.join(missing)}, so nothing would be shown of it"
    w.note(whole=left.digests([p for paths in found.values() for p in paths]))


@when("every process of the first server is killed with SIGKILL")
def first_killed(context):
    kill(context, context.world.noted("first"))


def kill(context, server):
    """Every process of the server killed, its stalled run's among them where it has one."""
    ran = server.container.kill()
    if "stalled" in context.world.notes:
        assert len(ran) > 1, f"the stalled run had no process of its own when its server was killed: {ran}"


def left_there(context):
    """What the servers that ended left in the shared folders, the first one's start on."""
    w = context.world
    folders = w.noted("shared")
    now = look(folders.top, lambda: left.everything(folders.top))
    return left.left(w.noted("before_all"), now, folders.state, folders.files / "out")


def check_gone(context):
    """Fails where anything the killed server left is still there. The next one's own is none of it."""
    still = look(context.world.noted("shared").top, lambda: left.there(context.world.noted("left")))
    assert not still, f"these are left of the first server's: {[str(p) for p in still[:20]]}, {len(still)} in all"


@then('"shared" holds a scratch folder and a partial artifact of the first server\'s')
def holds_scratch_and_partial(context):
    w = context.world
    found = left_there(context)
    scratch = w.noted("scratch")
    assert set(scratch) <= found and all(p.is_dir() for p in scratch), f"of {scratch} there are left {sorted(found)}"
    parts = left.holding(set(w.noted("partial")) & found, w.noted("sent"), PUT_SIZE // 2)
    assert parts, f"of the partial files {w.noted('partial')} none is left as it was: there are {sorted(found)}"
    w.note(left=found)


@when('a second server of "shared" is started')
def second_started(context):
    w = context.world
    w.endpoint(folders=w.noted("shared"), work=True)


@then("once it answers requests no temporary file or folder of the first server's is left in \"shared\", nor its "
      "lock's file")
def nothing_left(context):
    answers(context.world.the_server())
    # Its lock's file is one of these, where it had one: the module says what that shows.
    check_gone(context)


@then("everything noted is byte for byte as it was")
def whole_unchanged(context):
    read(context.world.noted("shared"))
    changed = left.changed(context.world.noted("whole"))
    assert not changed, "; ".join(changed)


# --- beside a running server (BS-92, BS-93)


@when('a second server of "shared" is started and answers requests')
def second_answers(context):
    start(context)


@when('a third server of "shared" is started and answers requests')
def third_answers(context):
    start(context)


@then("the run of {steps:d} steps is still working")
def still_working(context, steps):
    w = context.world
    call = w.noted("long")
    assert steps == w.noted("steps")
    call.get()
    assert call.task.get("status") == "working", (
        f"the run of {steps} steps has ended, so nothing is shown of one that works: {call.said()}")
    still_runs(w.noted("long_process"), f"the run of {steps} steps", call)


@then("the run of {steps:d} steps ends well, its result naming a weights artifact")
def long_ends_well(context, steps):
    w = context.world
    call = w.noted("long").finish()
    assert steps == w.noted("steps")
    named = call.good().get("weights")
    files = weights.members(w.noted("first").fetch(named, "the result at `weights`"))
    assert weights.document(files).get("steps") == steps, f"its academia.json is {weights.document(files)}"


def scratch_there(context):
    return look(context.world.noted("shared").top, lambda: left.there(context.world.noted("scratch")))


@then("the stalled run's scratch folder is still there")
def scratch_still_there(context):
    w = context.world
    gone = [str(p) for p in w.noted("scratch") if p not in scratch_there(context)]
    assert not gone, f"of the stalled run's scratch folder, {gone} is gone"
    if "training" in w.notes:
        assert running(w.noted("training")), "the stalled run's process has ended meanwhile: nothing is shown"
    else:
        call = w.noted("stalled")
        assert call.get().get("status") == "working", f"the stalled run has ended meanwhile: {call.said()}"
        still_runs(w.noted("stalled_process"), "the stalled run", call)


@then("the stalled run's scratch folder is gone")
def scratch_gone(context):
    still = [str(p) for p in scratch_there(context)]
    assert not still, f"of the stalled run's scratch folder, {still} is still there"


@given('a first server of "shared", run under another process that is its container\'s first and outlives it, on '
       "which the fine-tune with {given} is stalled at step {n:d}")
def first_outlived(context, given, n):
    w = context.world
    w.note(first=start(context, outlived=True))
    stall(context, given, n)


@when("the first server's own process alone is killed with SIGKILL, its training process going on")
def server_alone_killed(context):
    w = context.world
    container = w.noted("first").container
    server, training, started = own_processes(container.processes(), container.init())
    assert training, "the stalled run has no process of its own"
    container.kill_only(server)
    time.sleep(OUTLIVES_WAIT)
    assert container.alive(), "the container ended with its server"
    assert running(training) == training, f"the training process ended with its server, so nothing is shown: {training}"
    w.note(training=training, started=started)


@when("that training process is killed with SIGKILL")
def training_killed(context):
    w = context.world
    container = w.noted("first").container
    container.kill_only(w.noted("training"))
    still = wait_ended(w.noted("started"), ENDS_WAIT)
    assert not still, f"the training process was killed, and what it started still runs: {still}"
    assert container.alive(), "the container ended with the training process, and did not outlive it"


# --- with no --state (BS-94), and a started server (BS-97)


@when("every process of it is killed with SIGKILL")
def it_is_killed(context):
    w = context.world
    server = w.the_server()
    if isinstance(server, Endpoint):
        # The folder that holds an artifact the server was given is its temporary state.
        named = server.give(data.texts()[0])
        tmp = w.noted("tmp")
        own([tmp])
        held = [p for p in tmp.rglob(named["artifact"][7:]) if p.is_file()]
        assert len(held) == 1, f"the artifact was kept in the temporary directory as {held}"
        w.note(temporary_state=tmp / held[0].relative_to(tmp).parts[0])
    kill(context, server)


@then("its temporary state folder is there")
def temporary_state_there(context):
    folder = context.world.noted("temporary_state")
    assert folder.is_dir(), f"{folder} is gone, before another server has started"


@when('another server with no "--state" is started in that temporary directory and answers requests')
def another_in_tmp(context):
    w = context.world
    answers(w.endpoint(state=False, tmp=w.noted("tmp")))


@then("the killed server's temporary state folder is gone")
def temporary_state_gone(context):
    folder = context.world.noted("temporary_state")
    assert not look(context.world.noted("tmp"), lambda: left.there([folder])), f"{folder} is still there"


@given('a started server given two fresh folders as its "/state" and "/work", on which the fine-tune with {given} is '
       "stalled at step {n:d}")
def started_stalled(context, given, n):
    w = context.world
    w.use(Started(kept=fresh(context)))
    stall(context, given, n)


@then('its "/work" holds a scratch folder')
def work_holds_scratch(context):
    w = context.world
    found = left_there(context)
    assert set(w.noted("scratch")) <= found, f"of {w.noted('scratch')} there are left {sorted(found)}"
    w.note(left=found)


@when("another started server given those folders answers requests")
def another_started(context):
    w = context.world
    answers(w.use(Started(kept=w.noted("shared"))))


@then("no temporary file or folder of the first's is left in them")
def nothing_left_in_them(context):
    check_gone(context)


# --- academia pack (BS-95)


@given('the files of the tiny model padded past {mib:d} MiB with a file academia pack keeps under "{under}"')
def padded_files(context, mib, under):
    assert under == "hf/"
    image()     # with none there is nothing to make files for
    w = context.world
    source = data.tiny_files(w.folder() / "in")
    padding = source / "padding.safetensors"
    padding.write_bytes(weights.padding((mib + 4) << 20))
    padding.chmod(0o644)
    assert sum(p.stat().st_size for p in source.iterdir()) > mib << 20
    w.note(source=source)


@given('"academia pack" is run on them with a fresh "ACADEMIA_WORK", and killed with SIGKILL once its scratch folder '
       "is there")
def pack_killed(context):
    w = context.world
    folders, out = Folders(w.folder()), w.folder()
    pack = w.container(["academia", "pack", "/in", "/out/weights.tar"],
                       [tmpfs("/tmp", 256), bind(w.noted("source"), "/in", True), bind(out, "/out"),
                        bind(folders.top, SERVED)], env=[f"ACADEMIA_WORK={folders.inside(folders.work)}"])
    deadline = time.monotonic() + PACK_WAIT
    while not any(p.is_dir() for p in left.inside(folders.work)):
        assert pack.alive() and time.monotonic() < deadline, (
            f"academia pack made no scratch folder under its ACADEMIA_WORK: it wrote {pack.log()[-800:]!r}")
        time.sleep(0.02)
    pack.kill()
    status = pack.wait(0)
    read(folders)
    scratch = [p for p in left.inside(folders.work) if p.is_dir()]
    if status != 137 or not scratch or (out / "weights.tar").exists():
        raise Missing(f"academia pack was not killed in time: it exited {status}, and left {scratch} and "
                      f"{[p.name for p in out.iterdir()]}")
    w.note(shared=folders, scratch=scratch)


@when('a server is started with that "ACADEMIA_WORK" and answers requests')
def server_with_that_work(context):
    start(context)


@then("that scratch folder is gone")
def that_scratch_gone(context):
    scratch_gone(context)


# --- what cannot be removed (BS-96)


@given('the scratch folder that a killed server left in its "ACADEMIA_WORK" with a run stalled')
def scratch_left(context):
    w = context.world
    fresh(context)
    w.note(first=start(context))
    stall(context, 'a checkpoint every 2, "step_timeout" 0 and "test_stall_at_step" 3', 3)
    kill(context, w.noted("first"))
    gone = [p for p in w.noted("scratch") if p not in scratch_there(context)]
    assert not gone, f"of the killed server's scratch folder, {gone} is gone"


def a_folder_within(scratch):
    """A folder within a scratch folder that is there, one that holds nothing first; made where there is none."""
    found = sorted((p for p in scratch.rglob("*") if p.is_dir() and not p.is_symlink()),
                   key=lambda p: (any(p.iterdir()), str(p)))
    if found:
        return found[0]
    made = scratch / "mounted"
    made.mkdir()
    return made


@when('a server is started with that "ACADEMIA_WORK", a folder within that scratch folder being a mount point in its '
      "container")
def server_with_mount(context):
    w = context.world
    folders, scratch = w.noted("shared"), w.noted("scratch")
    within = a_folder_within(scratch[0])
    at = folders.inside(within)
    mounted = w.folder()
    server = w.endpoint(folders=folders, work=True, mounts=[bind(mounted, at)])
    ran = server.container.inside(["cat", "/proc/self/mountinfo"])
    points = [line.split()[4] for line in ran.out.splitlines() if len(line.split()) > 4]
    if ran.status != 0 or at not in points:
        raise Missing(f"{at} is no mount point in the server's container: {points}")
    w.note(mounted=(within, at))


@then("the server answers requests")
def the_server_answers(context):
    answers(context.world.the_server())


def names_path(log, path):
    """Whether the log names the whole path, and not only one that begins or ends with it."""
    return re.search(rf"(?<![\w./-]){re.escape(path)}(?![\w./-]*[\w-])", log) is not None


@then("its standard error names that folder")
def log_names_folder(context):
    w = context.world
    within, at = w.noted("mounted")
    log = logs.until(w.the_server().log, lambda text: names_path(text, at))
    assert names_path(log, at), f"the server does not name {at}: it wrote {log[-1500:]!r}"
    assert os.path.lexists(within), f"{within} is gone, though it was a mount point"


@when('another server is started with that "ACADEMIA_WORK" and no such mount, and answers requests')
def another_without_mount(context):
    context.world.the_server().container.stop()
    start(context)
