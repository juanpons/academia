"""Part 2: the checkpoint's file, at an endpoint and in `/state` (FS-25, FS-70; BS-97, BS-105, BS-106).

- **"Its checkpoint"** is the one file `<digest>/checkpoint.tar` of the server's `--state` folder.
  Where there is none, or more than one, the step fails.
- **"Byte for byte as it was"**, after a call that was made to stall: the call's error names the
  step it stalled at, so that it is the stall that ended it, and no refusal before it began.
"""
import os

from behave import given, then

from support import left, weights
from support.containers import own


def checkpoint(context):
    server = context.world.the_server()
    own([server.state])
    found = left.whole(server.state)["checkpoint"]
    assert len(found) == 1, f"the server's --state holds the checkpoints {[str(p) for p in found]}, not one"
    return found[0]


@given("its checkpoint is noted")
def checkpoint_noted(context):
    context.world.note(checkpoint=left.digests([checkpoint(context)]))


@then("the checkpoint is byte for byte as it was")
def checkpoint_unchanged(context):
    w = context.world
    _, args = w.remake()
    stalled = args.get("test_stall_at_step")
    if stalled is not None:
        text = w.last().text()
        assert f"step {stalled}" in text, f"the run did not end at its stalled step {stalled}: {text!r}"
    checkpoint(context)
    changed = left.changed(w.noted("checkpoint"))
    assert not changed, "; ".join(changed)


@given('"sequences" is taken out of its checkpoint\'s "run.json", which gave it as {n:d}')
def sequences_taken_out(context, n):
    file = checkpoint(context)
    changed = file.with_name("changed")
    changed.write_bytes(weights.without_sequences(file.read_bytes(), n))
    changed.chmod(file.stat().st_mode & 0o777)
    os.replace(changed, file)
    assert "sequences" not in weights.document(weights.members(file.read_bytes()), "run.json")


# --- a started server's (BS-97)


@given('its "/state/checkpoint.tar" is noted')
def state_checkpoint_noted(context):
    server = context.world.the_server()
    own([server.state])
    file = server.state / left.CHECKPOINT
    assert file.is_file(), f"/state holds no {left.CHECKPOINT}: it holds {[p.name for p in left.inside(server.state)]}"
    context.world.note(checkpoint=left.digests([file]))


@then('"/state/checkpoint.tar" is byte for byte as it was')
def state_checkpoint_unchanged(context):
    own([context.world.the_server().state])
    changed = left.changed(context.world.noted("checkpoint"))
    assert not changed, "; ".join(changed)
