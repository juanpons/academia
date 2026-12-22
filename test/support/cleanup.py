"""Cleaning up: every step is tried, whatever became of the ones before it, and what failed is told
together, without taking the place of a scenario's own result.

- `every` tries all its steps and gives what failed; `all_of` fails with all of it at the end.
- `quietly` is for a step beside a result that must not be hidden: what fails is noted.
- `tell` writes what failed, noted before or given, to the process's own standard error, since
  behave shows what a hook printed only where the hook failed.
"""
import sys

_noted = []


class Failed(AssertionError):
    """Something could not be cleaned up."""


def note(text):
    _noted.append(text)


def every(steps):
    """Each of `steps` tried: what each that failed says."""
    out = []
    for step in steps:
        try:
            step()
        except Exception as e:  # noqa: BLE001 - one failure never keeps the rest from being tried
            out.append(f"{type(e).__name__}: {e}")
    return out


def all_of(*steps):
    """Each of `steps` tried; then fails, saying all that failed, if any did."""
    failed = every(steps)
    if failed:
        raise Failed("; ".join(failed))


def quietly(step):
    for text in every([step]):
        note(text)


def tell(where, failed=()):
    """What was noted since the last time, and `failed`, written together: what was told."""
    told = [*_noted, *failed]
    _noted.clear()
    if told:
        print(f"academia's tests, cleaning up after {where}:", *[f"  - {t}" for t in told],
              sep="\n", file=sys.__stderr__, flush=True)
    return told
