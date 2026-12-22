"""What a call was answered, and what a command refused, judged: what several topics' steps share."""
import re

from support import mcp


def error_problems(call, cls=None):
    """What keeps the call's result from being an error, of the class `cls` when it is given."""
    result = call.answer()
    out = [] if result.get("isError") is True else [f"isError is {result.get('isError')!r}"]
    if cls is not None and call.meta().get(mcp.CLASS) != cls:
        out.append(f"its class is {call.meta().get(mcp.CLASS)!r}, not {cls}")
    return out


def check(problems, call):
    assert not problems, "; ".join(problems) + f": {call.tool} was answered {call.said()}"


def complaint(call):
    """The call's complaint; fails when its result is none."""
    got = call.meta().get(mcp.COMPLAINT)
    problems = error_problems(call)
    if not (isinstance(got, dict) and isinstance(got.get("artifact"), str) and isinstance(got.get("reason"), str)):
        problems.append("it holds no drome/complaint with an artifact and a reason")
    elif mcp.CLASS in call.meta():
        problems.append("a complaint carries no class, and it has one")
    check(problems, call)
    return got


def complains_of(call, data, what):
    got = complaint(call)
    want = mcp.digest_of(data)
    check([] if got["artifact"] == want else [f"it complains of {got['artifact']}, not of {what}, {want}"], call)
    return got["reason"]


def complete(call):
    """What keeps the call from having been answered a complete result, in the call."""
    result = call.first.result
    if not isinstance(result, dict):
        return [f"it was answered {call.first.said()}, not a result"]
    out = []
    if call.task is not None or "taskId" in result:
        out.append("it was answered a task")
    # The older revision has no resultType.
    allowed = ("complete",) if call.client.revision == mcp.MODERN else ("complete", None)
    if result.get("resultType") not in allowed:
        out.append(f"its resultType is {result.get('resultType')!r}, not complete")
    return out


def key_problems(got):
    """What keeps a call from having been answered with its run's key, working."""
    out = [] if not got.answer().get("isError") else ["it is an error"]
    doc = got.structured()
    if not (isinstance(doc.get("run"), str) and doc["run"]):
        out.append("it holds no run")
    if doc.get("state") != "working":
        out.append(f"its state is {doc.get('state')!r}, not working")
    if not (isinstance(doc.get("status"), str) and doc["status"]):
        out.append("it holds no status")
    return out + complete(got)


def check_key(got):
    """The key of the run the call was answered with; fails where it was answered otherwise."""
    assert got.result is not None, f"the call was answered no result: {got.said()}"
    check(key_problems(got), got)
    return got.structured()["run"]


# --- what a command refused

USAGE = re.compile(r"\s*usage:", re.I)
LISTING = re.compile(r"\s*(?:(?:optional|positional) arguments|options|arguments|commands):\s*$", re.I)
OPENING, CLOSING = "[({<", "])}>"


def refusal(text):
    """What a command wrote to say why it refused: `text` without its usage, which may wrap over
    several lines, and without a help's lists of options, since both name options that the
    refusal is not about. No form is asked of the message itself.

    A usage goes on in the next line while a bracket is open, and in an indented line that begins
    with one. A list goes on while its lines are indented."""
    out, usage, listing, depth = [], False, False, 0
    for line in text.splitlines():
        stripped = line.strip()
        indented = line[:1].isspace() and bool(stripped)
        if USAGE.match(line):
            usage, listing, depth = True, False, 0
        elif usage and stripped and (depth > 0 or (indented and stripped[0] in OPENING)):
            pass
        elif LISTING.match(line):
            usage, listing = False, True
            continue
        elif listing and indented:
            continue
        else:
            usage = listing = False
            out.append(line)
            continue
        depth = max(0, depth + sum(line.count(c) for c in OPENING) - sum(line.count(c) for c in CLOSING))
    return "\n".join(out)


def refuses(text, option):
    """Whether a command's refusal, not its usage, names the option, which is no part of another."""
    return re.search(rf"(?<![\w-]){re.escape(option)}(?![\w-])", refusal(text)) is not None


def names_device(line, url, device):
    """Whether the line names the device as a word of its own, outside the address."""
    return re.search(rf"(?<!\w){re.escape(device)}(?!\w)", line.replace(url, " ")) is not None


# --- validate's line, and train's reason


def line_problems(line, n, trained):
    """What keeps `line`, of validate's `why`, from being what FS-47 says: `line <n>: not a training
    example: <reason>`, with no line where `n` is None, as for an item that is one document; and,
    whole, `trained`, the reason of train's complaint about an artifact where that example is the
    first train refuses, for its shape."""
    begins = ("" if n is None else f"line {n}: ") + "not a training example: "
    out = []
    if not (line.startswith(begins) and line[len(begins):].strip()):
        out.append(f"validate's line, {line!r}, is not {begins!r} and a reason")
    if line != trained:
        out.append(f"validate's line is {line!r}, and the reason of train's complaint is {trained!r}")
    return out
