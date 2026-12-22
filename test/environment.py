"""behave's hooks. Each scenario has a World of its own (support/world.py): the servers, containers
and folders its steps make, ended and removed after it. The image is unpacked once for the whole
run, and its folder removed at the run's end (support/images.py).

A server is started by the step that gives it, not here: with no image, every scenario then
fails at that step, saying there is none, and none errors.

What cannot be cleaned up is told on standard error, all together, and is no scenario's result: the
hooks raise nothing.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from support import cleanup, images  # noqa: E402
from support.world import World  # noqa: E402


def before_scenario(context, scenario):
    context.world = World()


def after_scenario(context, scenario):
    world = getattr(context, "world", None)
    if world is not None:
        cleanup.tell(f"{scenario.name} ({scenario.location})", world.close())


def after_all(context):
    cleanup.tell("the run", cleanup.every([images.forget]))
