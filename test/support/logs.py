"""What a server writes to its standard error, which reaches the test by another way than its
answers, and may come after them. It only grows, so that what is looked for in it later is looked
for in all that an earlier look would have seen, and more.

`log` is what gives all of it so far.
"""
import time

COMES = 10
SETTLES = 3


def until(log, holds, wait=COMES):
    """The log once `holds(log)` is true, or as it is after `wait` seconds: the caller judges it."""
    deadline = time.monotonic() + wait
    while True:
        got = log()
        if holds(got) or time.monotonic() > deadline:
            return got
        time.sleep(0.1)


def settled(log, wait=SETTLES):
    """The log `wait` seconds from now, for a line that must not be in it."""
    time.sleep(wait)
    return log()
