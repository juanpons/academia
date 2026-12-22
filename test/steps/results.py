"""What a call was answered: results, complaints, errors and statuses. A step that says "the answer",
"it" or "the result" says it of the last call the scenario made.

- **An error's reason** is the result's text, and a complaint's the `reason` of its
  `drome/complaint`.
- **What a text names** is read by support/phrases.py. A name in quotes is found as it is
  written; "step 3" and "layer 2" as those words, "5 s" as 5 seconds in either form, "3 layers" as
  that many layers or as the block count, and a bare number as a number of its own.
"""
import re

from behave import then

from support import phrases
from support.outcomes import check, complains_of, complete, error_problems

NAMES_A_STEP = re.compile(r"\bstep \d+\b")


def names(context, call, text, wanted):
    missing = phrases.not_named(text, wanted, context.world.look)
    check([f"its text does not name {m}" for m in missing], call)


# --- errors


@then('the answer is a complete result with "isError" true and the class "{cls}"')
def complete_error(context, cls):
    call = context.world.last()
    check(complete(call) + error_problems(call, cls), call)


@then('the result is complete, with isError true, of the class "{cls}"')
def result_complete_error(context, cls):
    complete_error(context, cls)


@then('the call ends with isError true, of the class "{cls}"')
def ends_with_error(context, cls):
    call = context.world.last()
    check(error_problems(call, cls), call)


@then('the answer is an error result of the class "{cls}" naming {wanted}')
def error_of_class_naming(context, cls, wanted):
    call = context.world.last()
    check(error_problems(call, cls), call)
    names(context, call, call.text(), wanted)


@then('its text says "{text}"')
def text_says(context, text):
    call = context.world.last()
    check([] if text in call.text() else [f"its text does not say {text!r}"], call)


@then('the answer is an error with the class "{rest}')
def error_of_class(context, rest):
    judge_error(context, rest)


@then('within {seconds:d} seconds the answer is an error with the class "{rest}')
def error_of_class_within(context, seconds, rest):
    call = context.world.last()
    judge_error(context, rest)
    check([] if call.took <= seconds else [f"it took {call.took:.0f} s"], call)


def judge_error(context, rest):
    """`rest` is the class, its closing quote, and what the reason says."""
    call = context.world.last()
    m = re.fullmatch(r'(\w+)"(?:, (?:its reason )?(?:beginning "(?P<begins>[^"]+)" and )?naming (?P<names>.+))?', rest)
    if not m:
        raise phrases.Unknown(f"an error with the class \"{rest}")
    check(error_problems(call, m.group(1)), call)
    text = call.text()
    if m.group("begins"):
        check([] if text.startswith(m.group("begins")) else [f"its reason does not begin {m.group('begins')!r}"], call)
    if m.group("names"):
        names(context, call, text, m.group("names"))


# What BS-58 and BS-59 have a text say: the patterns that show it said so, in any case.
SAYS = {
    "no SYCL device was found": (r"\bno sycl device",),
    "the image answers on the CPU alone": (r"\bimage\b", r"\bcpu alone\b"),
}


@then("its text names {wanted}")
def text_names(context, wanted):
    call = context.world.last()
    wanted, _, says = wanted.partition(" and says ")
    names(context, call, call.text(), wanted)
    if says:
        check([f"its text does not say that {says}" for p in SAYS[says] if not re.search(p, call.text(), re.I)], call)


# --- what a result does not hold


@then('it holds no "run" and is no task')
def no_run_and_no_task(context):
    call = context.world.last()
    problems = complete(call)
    if "run" in call.structured():
        problems.append("it holds a run")
    check(problems, call)


@then('it holds no "{field}"')
def it_holds_no(context, field):
    call = context.world.last()
    check([f"it holds a {field}"] if field in call.structured() else [], call)


@then('the result holds no "{field}"')
def result_holds_no(context, field):
    it_holds_no(context, field)


@then("the result names no weights")
def names_no_weights(context):
    it_holds_no(context, "weights")


@then('the result names no weights and holds no "{field}"')
def names_no_weights_and_no(context, field):
    it_holds_no(context, "weights")
    it_holds_no(context, field)


# --- complaints


@then('the answer is a complaint naming the digest of "{name}", its reason holding {wanted}')
def complaint_of(context, name, wanted):
    call = context.world.last()
    names(context, call, complains_of(call, context.world.one(name), name), wanted)


# --- statuses


@then("no status of the run names a step")
def no_status_names_a_step(context):
    call = context.world.last()
    found = [s for s in call.statuses() if NAMES_A_STEP.search(s)]
    check([f"its statuses name steps: {found[:3]}"] if found else [], call)


def first_status(call, want):
    got = call.statuses()
    if not got:
        check(["it showed no status: it was answered no task"], call)
    check([] if got[0] == want else [f"its first status is {got[0]!r}, not {want!r}; then {got[1:4]}"], call)


@then('the run\'s first status is "{status}", and the weights\' "academia.json" gives "{device}"')
def first_status_and_device(context, status, device):
    call = context.world.last()
    first_status(call, status)
    got = context.world.document().get("device")
    check([] if got == device else [f"its academia.json gives the device {got!r}, not {device}"], call)


@then('the run\'s first status is "{status}"')
def run_first_status(context, status):
    first_status(context.world.last(), status)


@then('the first status is "{status}"')
def the_first_status(context, status):
    first_status(context.world.last(), status)
