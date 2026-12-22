"""`academia serve`: one MCP server whose tools are `train`, `pretrain`, `answer` and `validate`, with
`view` and `cancel` for a client that keeps no tasks. It keeps drome's tool specification,
TOOLS.md (FS-1 to FS-13).

    academia serve                                    # standard input and output: a started server
    academia serve --http <host>:<port> [--state <directory>] [--device <device>] [--files <directory>]

- **MCP** is spoken with the MCP Python SDK, in its revision 2026-07-28 with no handshake and in
  2025-06-18 with one: its low-level server, to which this module adds the two methods of the
  extension `io.modelcontextprotocol/tasks` it keeps a run by, `tasks/get` and `tasks/cancel`.
  With `--http` it is served as Streamable HTTP under `/mcp`, beside the artifact routes of T-12.
- **Each tool's arguments** are its options, under their names without the dashes and with `_`
  for `-`, and its inputs as artifacts (FS-2). The `inputSchema` is read from the tool's
  parser, so an option and its default are written once; an argument is turned back into the
  option and parsed by that parser. What the arguments alone show to be wrong is refused at the
  call, as an error result of the class `underspecified`, whether or not the call declares
  tasks: no run is started, and no file opened (FS-3, FS-43, FS-49).
- **A run of `train`, `pretrain` or `answer` is a task** (T-6 to T-10): the call is answered at
  once, the run goes on in a thread of this server that watches its child process, and
  `tasks/get` answers how far it is (FS-24, FS-42). Of a training, each step at which a
  checkpoint is due is shown to one `tasks/get` in turn, so a client that asks less often than
  checkpoints are due still sees every one, and the step is told anew at least every 60 s.
  `validate` ends in the call.
- **A client that declares no tasks**, in either revision, is answered a long run at once with a
  complete result naming the run by its key, the id its task has (FS-4): `view` reads the run
  by that key and `cancel` stops it (FS-5, FS-6). The same call again while its run works,
  with no idempotency key, is answered that run's key (FS-7).
- **`--files <directory>`**, at an endpoint: where an argument takes an artifact it also takes
  `{"path": "<p>"}`, a file of that folder (academia.paths), and each artifact a result names is
  also written there as `out/<hex>`, the result naming it as `path`, in its text too (FS-8). A
  path is refused at the call, before any file is opened, where the server has no folder, where
  it is absolute, where it leads, its symbolic links followed, outside the folder, and where it
  names no file (FS-9). The call is answered before its files are read: its run copies them among
  the artifacts, each path checked again, and reads the copies (FS-71).
- **A failure** is a result with `isError`, its reason as its text and its class in `_meta` as
  `drome/class`; a complaint about an artifact the call was given is one whose `_meta` holds
  `drome/complaint` in place of a class. A failure of academia's own is `transient` (FS-66).
- **A started server's** artifacts are the files of `/artifacts` and `/out`, its checkpoint is
  `/state/checkpoint.tar` where there is a `/state`, and its device is the GPU of
  `/run/tool/resources.json`. **At an endpoint**, artifacts are put and read by T-12's routes
  into `<state>/artifacts`, the checkpoint is `<state>/<key>/checkpoint.tar`, and the device is
  `--device`, and where not given the first GPU the image's backend finds, `cpu` where it finds
  none (FS-23, FS-25, FS-62).
- **What is temporary** has the server's id in its name, in folders it has locked; as it starts,
  and before it answers, it removes what academias that have ended left (academia.temporary).
- **What it serves for drome**, its template and its skill, are MCP resources (FS-11, FS-12).

Anything else on standard output would break a started server's stream (T-13): the SDK points
descriptor 1 at standard error while it serves it, and a child's output is sent there."""
import argparse
import collections
import contextlib
import hashlib
import json
import os
import re
import signal
import socket
import stat
import sys
import tempfile
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from academia import __version__, answer, backend, ending, paths, pretrain, served, temporary, tool, train, validate
from academia import files as places

TASKS = "io.modelcontextprotocol/tasks"
CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
KEY = "drome/idempotencyKey"
CLASS = "drome/class"
COMPLAINT = "drome/complaint"
INVALID_PARAMS = -32602
PATH = "/mcp"
# How often a client is told to ask about a task, and how long one that ended is kept.
POLL_MS = 1000
KEPT_SECONDS = 24 * 3600
# A server ends within 5 seconds of SIGTERM: what its runs, and then its open requests, are given.
RUNS_END, REQUESTS_END = 1.0, 1
# A started server ends once its standard input closes. Its runs are given more than the second
# between two looks at a child (academia.tool).
STARTED_RUNS_END = 3.0
# What removing the server's own temporary files is given, last: what is left then is removed by
# the next start, since the system lets go of the locks as the process ends (FS-70).
REMOVED = 1.5
# A task's status is told anew at least this often while it trains (FS-24).
STATUS_EVERY = 60.0


def starting(device):
    """A run's status before its first step or its first answer (FS-24, FS-42): its device, so that
    a run on the wrong device is seen while it runs."""
    return f"starting on {device}"

ARTIFACT = {
    "type": "object",
    "description": "An artifact, named by its digest and its size.",
    "properties": {"artifact": {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$"},
                   "bytes": {"type": "integer", "minimum": 0}},
    "required": ["artifact", "bytes"],
}

PATH_ARGUMENT = {
    "type": "object",
    "description": "A file of the folder this server was started with as --files, by its path relative to "
                   "that folder.",
    "properties": {"path": {"type": "string", "minLength": 1}},
    "required": ["path"],
}

ONE_ARTIFACT = '{"artifact": "sha256:<hex>", "bytes": <n>}'

INSTRUCTIONS = (
    "academia trains small language models and judges with them. `train` fine-tunes a model's weights with "
    "LoRA on training examples and answers the merged model; `pretrain` learns a tokenizer and a model from "
    "text alone; `answer` answers cases with a model's weights, for the caller to judge; `validate` names "
    "what `train` or `pretrain` would refuse in a training file. Inputs and outputs are artifacts, named by "
    "digest. A run of `train`, `pretrain` or `answer` is kept as a task of the extension "
    "io.modelcontextprotocol/tasks, whose statusMessage says how far it is. A client that keeps no tasks is "
    "answered such a run at once with its key, `run`: read it with `view` until its state is no longer "
    "`working`, and stop it with `cancel`.")

# What each tool's description gains at an endpoint started with --files (FS-8).
WITH_FILES = (" This server was started with a folder of its host: wherever an argument takes an artifact it "
              "also takes {\"path\": \"<p>\"}, a file of that folder by its path relative to it, and each "
              "artifact the result names is also written under the folder as out/<hex>, which the result "
              "names as `path`.")
# What a tool whose run is long says of a client that keeps no tasks (FS-4).
NO_TASKS = (" A client that declares no tasks is answered at once with {run, state: working, status}: `run` is "
            "the run's key, which `view` reads and `cancel` stops; the same call again while the run works "
            "is answered the same run.")

RUN_ARGUMENT = {"type": "object", "properties": {"run": {"type": "string", "description": "The run's key."}},
                "required": ["run"]}
RUN_TOOLS = {
    "view": "Reads a run of `train`, `pretrain` or `answer` by its key, the `run` its call was answered with. "
            "The result's structuredContent holds `run` and `state`: `working` with `status`, how far it is; "
            "`completed` with `result`, the structuredContent the call would have been answered with; "
            "`failed` with `error`, its message and its class; or `cancelled`. A run is kept for a day after "
            "it ends. A key this server does not keep is an error naming it.",
    "cancel": "Stops a run of `train`, `pretrain` or `answer` by its key, and answers {run, state: cancelled}. "
              "A run that has ended is left as it is, and its state answered: its result is still read with "
              "`view`. A key this server does not keep is an error naming it.",
}


class Tool:
    """`artifacts` is {argument: whether it is a list of artifacts}; `problem(args)` says why the
    parsed options do not go together, or None."""

    def __init__(self, name, add, artifacts, required, description, state_key=(), any_of=(), task=True,
                 problem=None):
        self.name, self.add, self.artifacts, self.required = name, add, artifacts, required
        self.description, self.state_key, self.any_of, self.task = description, state_key, any_of, task
        self.problem = problem


# What each option is, for a model that reads the schema: an option's own help where it has one.
SAYS = {
    "rank": "LoRA's rank.",
    "alpha": "LoRA's alpha; 2 x rank where not given.",
    "targets": "The modules LoRA adapts, their names joined by commas.",
    "lr": "The learning rate.",
    "epochs": "How many times every sequence, an answer with its prompt, is trained on; ignored where steps "
              "is given.",
    "seed": "The seed of every random choice: the same inputs and seed give the same run.",
    "max_seq_len": "The most tokens a sequence, an answer with its prompt, may have once laid out by the "
                   "base's chat template; a longer one is refused, not cut.",
    "checkpoint_every": "Steps between two checkpoints, written where the server was given state to keep them "
                        "in; a run that finds its own checkpoint trains only the steps after it.",
    "gguf_type": "The type of the GGUF written beside the model, such as q8_0, f16 or q4_k_m.",
    "layers": "The model's layers.",
    "hidden": "The model's hidden size, a multiple of heads.",
    "heads": "The model's attention heads.",
    "seq_len": "The tokens of one training window, and the model's context.",
    "batch": "The windows of one step.",
    "steps": "The steps to train.",
}

TOOLS = {
    "train": Tool(
        "train", train.add_arguments, {"model": False, "examples": True}, ["model", "examples"],
        "Fine-tunes a model with LoRA and answers the merged model. Give `model`, one weights artifact (a "
        "tar of hf/, model.gguf and academia.json, as `academia pack` and this tool write it), and "
        "`examples`, a list of artifacts each holding one training example as a JSON document, or many as "
        "JSON Lines: {\"messages\": [...]} with a message from user and ending with the assistant's reply. "
        "Each answer is learnt as a sequence of its own, after its prompt, and a step trains one sequence. "
        "Every example is checked before any step, and one that is no training example is refused by its digest. "
        "The result's structuredContent names the new weights artifact at `weights` and holds its academia.json at "
        "`academia`: the steps trained, the loss at the first and the last, the device. With `trial` it trains "
        "that many steps on the longest sequences and names a report at `report` in place of weights: how "
        "long a step and the save take, and the memory used. The run is long: it is answered as a task whose "
        "statusMessage is `step <n> of <total>, loss <loss>`.",
        state_key=("model", "examples")),
    "pretrain": Tool(
        "pretrain", pretrain.add_arguments, {"text": True}, ["text"],
        "Learns a byte-level BPE tokenizer and a small decoder in Llama's shape from text alone, and answers "
        "the model. Give `text`, a list of artifacts each holding UTF-8 text, and one of `steps` and `tokens`, "
        "how long to train; `layers`, `hidden`, `heads` and `vocab` shape the model. No artifact of `text` "
        "may be a model's weights: a model pretrained from text has no base. The result's structuredContent "
        "names the weights artifact at `weights` and holds its academia.json at `academia`. The run is long: "
        "it is answered as a task whose statusMessage is `step <n> of <total>, loss <loss>`.",
        state_key=("text",), any_of=("steps", "tokens")),
    "answer": Tool(
        "answer", answer.add_arguments, {"weights": False, "cases": False}, ["weights", "cases"],
        "Answers cases with a model, for the caller to judge. Give `weights`, one weights artifact as "
        "`academia pack`, `train` and `pretrain` write it, and `cases`, one artifact of JSON Lines, each line "
        "{\"case\": <a whole number of at least 1, each once>, \"item\": {\"messages\": [{\"role\", \"content\"}, "
        "...]}}, the messages holding the case's own system prompt where it has one. The model is loaded once, "
        "and each case completed greedily, with thinking off, up to the model's end of turn or 2,048 tokens. "
        "The result's structuredContent is {\"answers\": [{\"case\", \"answer\"}]}, in the order of the lines. "
        "One line that is no such case refuses the whole call, naming the line. The run is long: it is "
        "answered as a task whose statusMessage is `case <i> of <n>`."),
    "validate": Tool(
        "validate", validate.add_tool_arguments, {"file": False}, ["file", "kind"],
        "Judges a training file before a run spends a GPU on it, with no model. Give `file`, one artifact, and "
        "`kind`: `chat`, read as `train` reads an artifact of its examples, or `corpus`, read as `pretrain` "
        "reads an artifact of its text, with the `separator` it would be given. The result's "
        "structuredContent is {\"result\": \"pass\" or \"fail\", \"why\"}: for `fail`, `why` holds one line for "
        "each example, or for the text, that would be refused, with the reason the tool would give. It "
        "judges an example's shape, not its length, which is the model's to say.",
        task=False, problem=validate.problem),
}


# --- arguments, as each tool's options


class Refused(Exception):
    """The tool's parser refused what it was given."""


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Refused(message)


def parser_of(name):
    p = Parser(prog=name, add_help=False, allow_abbrev=False)
    TOOLS[name].add(p)
    return p


def options_of(name):
    """{argument: the parser's action} of the tool's options."""
    return {a.dest: a for a in parser_of(name)._actions if a.option_strings}


def schema(name, files=False):
    """The tool's `inputSchema` (FS-2): each option under its argument's name with its type and
    its default, and each input as an artifact, or a list of them. An option kept for tests is
    taken, and not listed. With `files`, an input is an artifact or a file of the
    server's folder (FS-8)."""
    t = TOOLS[name]
    properties = {}
    one = {"anyOf": [ARTIFACT, PATH_ARGUMENT]} if files else ARTIFACT
    for argument, many in t.artifacts.items():
        if not many:
            properties[argument] = dict(one)
            continue
        # An empty list is the run's to answer, and not refused here (FS-3, FS-29).
        entries = [*(one["anyOf"] if files else [one]), {
            "type": "array", "items": one, "minItems": 1,
            "description": "Several artifacts, read in order as if each were an entry of its own."}]
        properties[argument] = {"type": "array", "items": {"anyOf": entries},
                                "description": "A list of artifacts. An entry is one artifact, or one list of them."}
    for dest, a in options_of(name).items():
        if a.help == argparse.SUPPRESS:
            continue
        if isinstance(a, argparse._StoreTrueAction):
            p = {"type": "boolean"}
        else:
            p = {"type": {int: "integer", float: "number"}.get(a.type, "string")}
        if a.choices:
            p["enum"] = list(a.choices)
        if a.default is not None:
            p["default"] = a.default
        said = argument_names(a.help) if a.help else SAYS.get(dest)
        if said:
            p["description"] = said
        properties[dest] = p
    out = {"type": "object", "properties": properties, "required": list(t.required)}
    if t.any_of:
        out["anyOf"] = [{"required": [n]} for n in t.any_of]
    return out


def argument_names(text):
    """`text` with each option it names written as its argument: `--max-seq-len` as `max_seq_len`."""
    return re.sub(r"--([a-z][a-z0-9-]*)", lambda m: m.group(1).replace("-", "_"), text)


def names_artifact(value):
    """Whether the value names an artifact as the schema has it, its size a whole number of at least
    0, or a file in its place by a path that is a text and not empty (FS-8), which is looked for
    later."""
    if tool.artifact_of(value) is None:
        return paths.named(value) and isinstance(value["path"], str) and value["path"] != ""
    size = value.get("bytes")
    return (isinstance(size, int) and not isinstance(size, bool)
            or isinstance(size, float) and size.is_integer()) and size >= 0


def names_artifacts(value):
    """Whether the value is a list each of whose entries is one of those, or a list of them that is
    not empty (FS-3)."""
    def entry(v):
        return bool(v) and all(map(names_artifact, v)) if isinstance(v, list) else names_artifact(v)

    return isinstance(value, list) and all(map(entry, value))


def entries(value):
    """An argument's value with each list within it as its entries, as a list of artifacts is read
    (tool.artifacts_of); one that is no list as it is."""
    if not isinstance(value, list):
        return value
    return [one for v in value for one in (v if isinstance(v, list) else [v])]


def keyed(value):
    """An argument's value as it keys a checkpoint (FS-25): a list within a list as its entries, and
    each artifact by its digest and its size alone, so that one sent back as a result named it,
    with its `path`, is the same."""
    if isinstance(value, list):
        return [keyed(v) for v in entries(value)]
    if tool.artifact_of(value) is None:
        return value
    return {k: value[k] for k in ("artifact", "bytes") if k in value}


def type_problem(a, value):
    """What to give in the value's place, where it is of another type than the option's, or None."""
    if isinstance(a, argparse._StoreTrueAction):
        return None if isinstance(value, bool) else "true or false"
    if a.type in (int, float):
        what = "a whole number" if a.type is int else "a number"
        # A text is no number, whatever it spells: the schema gives the type.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return what
        return what if a.type is int and isinstance(value, float) and not value.is_integer() else None
    return None if isinstance(value, str) else "a text"


def options(name, arguments):
    """The tool's arguments as its options, parsed by its own parser. Whatever the arguments alone
    show to be wrong ends the call `underspecified`: one the tool does not take, a value of another
    type than the schema gives, one that is missing, and options that do not go together."""
    t = TOOLS[name]
    known = options_of(name)

    def refuse(why):
        tool.fail("underspecified", f"{name}{why}")

    argv = []
    for argument, value in arguments.items():
        if argument not in t.artifacts and argument not in known:
            listed = sorted([*t.artifacts, *(d for d, x in known.items() if x.help != argparse.SUPPRESS)])
            refuse(f" takes no argument {argument}: it takes {', '.join(listed)}")
        shown = json.dumps(value)[:80]
        if argument in t.artifacts:
            if t.artifacts[argument] and not names_artifacts(value):
                refuse(f": {argument} is {shown}: give a list of artifacts, {ONE_ARTIFACT}, or of lists of them, "
                       "none of these empty or holding a list itself")
            if not t.artifacts[argument] and not names_artifact(value):
                refuse(f": {argument} is {shown}: give one artifact, {ONE_ARTIFACT}")
            continue
        a = known[argument]
        instead = type_problem(a, value)
        if instead:
            refuse(f": {argument} is {shown}: give {instead}")
        flag = a.option_strings[0]
        if isinstance(value, bool):
            argv += [flag] if value else []
        else:
            argv.append(f"{flag}={int(value) if a.type is int else value}")
    for argument in t.required:
        if argument not in arguments:
            if argument in t.artifacts:
                takes = ("a list of artifacts, each " if t.artifacts[argument] else "one artifact, ") + ONE_ARTIFACT
            else:
                takes = argument_names(known[argument].help or SAYS.get(argument, ""))
            refuse(f" needs {argument}: {takes}")
    try:
        args = parser_of(name).parse_args(argv)
    except Refused as e:
        refuse(f": {argument_names(str(e))}")
    why = ending.problem(args.test_end) or (t.problem(args) if t.problem else None)
    if why:
        refuse(f": {why}")
    return args


# --- results


def error(text, meta):
    out = {"content": [{"type": "text", "text": text}], "isError": True}
    if meta:
        out["_meta"] = meta
    return out


def inside(name, e):
    """The result of a call of `name` that a failure of academia's own, `e`, ended in this process:
    it may be gone at another try, and the whole of it is written to standard error (FS-66)."""
    traceback.print_exception(e, file=sys.stderr)
    sys.stderr.flush()
    return error(f"{name} failed inside academia: {type(e).__name__}: {e}", {CLASS: "transient"})


def summary(name, structured):
    """What the call made, for a reader of the result's text: one line, and one for each answer."""
    if "answers" in structured:
        found = structured["answers"]
        return "\n".join([f"{name}: {len(found)} answered", *(f"case {a['case']}: {a['answer']}" for a in found)])
    if "result" in structured:
        return f"{name}: {structured['result']}: {structured['why']}"
    parts = [f"{field} {v['artifact']} of {v['bytes']} bytes"
             + (f", written to {v['path']} under the server's folder" if v.get("path") else "")
             for field, v in structured.items() if isinstance(v, dict) and "artifact" in v]
    doc = structured.get("academia") or {}
    if doc.get("steps") is not None:
        parts.append(f"{doc['steps']} steps on {doc.get('device')}, loss {(doc.get('loss') or {}).get('last')}")
    return f"{name}: " + "; ".join(parts)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class Task(tool.Watch):
    """One kept run (T-6 to T-10). The run's thread tells it how far it is; `tasks/get` reads it."""

    def __init__(self, name, device="cpu", arguments=None, plain=False):
        self.id = uuid.uuid4().hex
        self.name = name
        # What it was called with, and whether by a client that declared no tasks and gave no
        # idempotency key: the same call again is then this run, while it works (FS-7).
        self.arguments = arguments
        self.plain = plain
        self.device = device
        self.lock = threading.Lock()
        self.state = "working"
        self.created = now()
        self.result = None
        self.ended = None
        # On the task's first answer, and so never passed by unseen, however fast the run (FS-24).
        self.message = starting(device)
        self.changed = time.monotonic()
        # The statuses not yet shown, the last step trained, and the last step a checkpoint was due at.
        self.queue = collections.deque()
        self.latest = None
        self.marked = None
        self.told = self.message
        self.stop = threading.Event()
        self.proc = None
        self.thread = None

    # What the run's thread calls (tool.Watch).

    def status(self, step):
        with self.lock:
            self.latest = tool.said(step["step"], step["total"], step["loss"])
            if step.get("mark"):
                self.marked = self.latest
                self.queue.append(self.latest)
                self.told = self.latest

    def progress(self, text):
        """How far a run that trains no step is: shown to the next reader, whoever it is (FS-42)."""
        with self.lock:
            self.latest = self.message = text
            self.changed = time.monotonic()

    def cancelled(self):
        return self.stop.is_set()

    def end(self, result, kept):
        """The run ended with `result`. Where it failed and left a checkpoint, the last status
        names the checkpoint's step, which is what the state holds."""
        with self.lock:
            if self.state != "working":
                return
            if result.get("isError") and kept and self.marked and self.told != self.marked:
                self.queue.append(self.marked)
            self.state, self.result, self.ended = "completed", result, time.monotonic()

    def cancel(self, ended=True):
        """The run is cancelled now, and its work stopped: the child and its descendants killed.
        With `ended`, one that had ended is cancelled too, its result dropped: after
        `tasks/cancel` a task is `cancelled`, whenever the run's own end came (T-9). Without it,
        one that had ended is left as it is (FS-6)."""
        with self.lock:
            working = self.state == "working"
            if not working and not ended:
                return
            if self.state != "cancelled":
                self.state, self.ended, self.result = "cancelled", time.monotonic(), None
                self.queue.clear()
        self.stop.set()
        if working:
            # What the server writes of the end of a run that was stopped (FS-6): its key, and
            # no class of failure, the run having had none.
            print(f"academia serve: the run {self.id} of {self.name} was cancelled, and its work stopped",
                  file=sys.stderr, flush=True)
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, 9)
            except (ProcessLookupError, PermissionError):
                pass

    def expired(self):
        return self.ended is not None and time.monotonic() - self.ended > KEPT_SECONDS

    def read(self):
        """The run as `view` answers it (FS-5), without its key: its state, with its status
        while it works, its result once it has ended well, and its error once it has failed."""
        with self.lock:
            state, result, latest = self.state, self.result, self.latest
        if state == "working":
            return {"state": "working", "status": latest or starting(self.device)}
        if state == "cancelled" or result is None:
            return {"state": "cancelled"}
        if result.get("isError"):
            meta = result.get("_meta") or {}
            cls = meta.get(CLASS) or ("upstream" if COMPLAINT in meta else "transient")
            text = "".join(p.get("text", "") for p in result.get("content") or [] if isinstance(p, dict))
            failed = {"message": text, "class": cls}
            if COMPLAINT in meta:
                failed["complaint"] = meta[COMPLAINT]
            return {"state": "failed", "error": failed}
        return {"state": "completed", "result": result.get("structuredContent")}

    def wire(self):
        """The task as `tools/call` and `tasks/get` answer it. Each answer shows the next status
        not yet shown; a run that ended is `working` until every one has been."""
        with self.lock:
            if self.queue:
                self.message, self.changed = self.queue.popleft(), time.monotonic()
            elif (self.state == "working" and self.latest and self.latest != self.message
                  and time.monotonic() - self.changed >= STATUS_EVERY):
                self.message, self.changed, self.told = self.latest, time.monotonic(), self.latest
            status = "working" if self.state == "completed" and self.queue else self.state
            out = {"taskId": self.id, "status": status, "createdAt": self.created, "lastUpdatedAt": now(),
                   "pollIntervalMs": POLL_MS, "statusMessage": self.message,
                   # A task lives as long as its run (T-10), and a day after it.
                   "ttlMs": None if status == "working" else max(0, int((KEPT_SECONDS - (time.monotonic() - self.ended)) * 1000))}
            if status == "completed":
                out["result"] = dict(self.result, resultType="complete")
            return out


def holds(path, digest, watching):
    """Whether the file is one of its own, no link of either kind, and holds the bytes of `digest`.
    One that cannot be read is not known to, and is not. Raises Cancelled where the call is."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        if os.path.islink(path):    # where O_NOFOLLOW is not known
            return False
        with os.fdopen(os.open(path, flags), "rb") as f:
            at, h = os.fstat(f.fileno()), hashlib.sha256()
            if not stat.S_ISREG(at.st_mode) or at.st_nlink != 1:
                return False
            for chunk in watching.chunks(f):
                h.update(chunk)
            return h.hexdigest() == digest
    except OSError:
        return False


class Academia:
    """The server's own state: where it reads and writes, and the runs it keeps."""

    def __init__(self, http=False, state=None, device=None, files=None):
        self.http = http
        self.keeps = state is not None
        self.state = Path(state) if state is not None else None
        self.device = device
        # The folder a file of which stands for an artifact (FS-8); None for a server given none.
        self.files = os.path.realpath(files) if files is not None else None
        # The folder its temporary state is in, locked as long as it runs; None where it has none.
        self.within = None
        self.tasks = {}
        self.by_key = {}
        self.lock = threading.RLock()
        # When the runs have had all the time they are given to end, once the server ends.
        self.stopped = None
        if http:
            # Given none, the GPU its backend finds, and cpu where it finds none (FS-23). What finds
            # it runs before anything temporary is made.
            self.device = device or backend.found()
            if self.state is None:
                # With no --state the artifacts live as long as the server, and no run resumes.
                # Another server removes the folder once this one, and all it started, has ended.
                place = temporary.mine.take(tempfile.gettempdir())
                self.within = place.path
                self.state = Path(temporary.mine.folder(place)[0])
            self.artifacts().mkdir(parents=True, exist_ok=True)

    def artifacts(self):
        return self.state / "artifacts"

    def clean_up(self):
        """Removes what academias that have ended left in the folders this server uses (FS-70), before
        it answers any request: its state's, or a started server's `/state`; `out/` under its
        files; those its scratch files may go to; and, where it has no --state, the temporary
        directory, for the state of others that had none. Never a started server's `/out`, which
        is made for it alone."""
        state = self.state if self.keeps else None if self.http else Path(tool.STATE)
        folders = places.scratch_bases()
        if not self.keeps:
            folders.append(tempfile.gettempdir())
        if self.files is not None:
            folders.append(os.path.join(self.files, "out"))
        if state is not None:
            folders.append(state)
            if self.keeps:
                folders.append(self.artifacts())
        for folder in {os.path.realpath(f): f for f in folders}.values():
            temporary.clean(folder)
        if self.keeps:
            try:
                with os.scandir(state) as found:
                    keys = [e.path for e in found if tool.is_hex(e.name) and e.is_dir(follow_symlinks=False)]
            except OSError as e:
                if os.path.lexists(state):
                    temporary.messages.say(f"academia serve: {state} could not be looked in for what others "
                                           f"left: {e}")
                return
            for key in keys:    # a checkpoint's folder, and no link to one (FS-25)
                temporary.clean(key, follow=False)

    def call_of(self, name, arguments):
        """Where this call reads and writes (academia.tool)."""
        t = TOOLS[name]
        keys = {k: keyed(arguments.get(k)) for k in t.state_key}
        if self.http:
            where = str(self.artifacts())
            checkpoint = (str(self.state / tool.state_key(name, keys) / tool.CHECKPOINT)
                          if self.keeps and t.state_key else None)
            return tool.Call(artifacts=where, out=where, checkpoint=checkpoint, device=self.device,
                             within=self.within)
        checkpoint = None
        if t.state_key and self.keeps:
            checkpoint = str(self.state / tool.state_key(name, keys) / tool.CHECKPOINT)
        elif t.state_key and os.path.isdir(tool.STATE):
            checkpoint = os.path.join(tool.STATE, tool.CHECKPOINT)
        given = tool.resources()
        gpus = given.get("gpus")
        return tool.Call(checkpoint=checkpoint, gpus=gpus if isinstance(gpus, list) else [], cpus=given.get("cpus"))

    def device_of(self):
        """The device a run of this server starts on, as its first status names it (FS-24, FS-42):
        the server's own at an endpoint; a started server's GPU, device 0 of the image's backend,
        and cpu where it was given none (FS-22, FS-45)."""
        if self.http:
            return self.device
        return backend.DEVICE if tool.resources().get("gpus") else "cpu"

    def outcome(self, name, arguments, watching=None):
        """One call run to its end: its result, as MCP carries it. (the result, whether a
        checkpoint is left). What it names is written under the folder too, if there is one, before a
        run drops its checkpoint (tool.Call.finish)."""
        call, meta, watching = None, None, watching or tool.Watch()
        watching.publish = lambda structured: self.with_paths(structured, watching)
        try:
            args = options(name, arguments)
            # What its files hold once they are copied is what the call reads, and what keys its
            # checkpoint (FS-25, FS-71).
            watching.wait(getattr(args, "test_copy_after", None) or 0)
            arguments = self.with_files(name, arguments, watching)
            ending.here(args.test_end, ending.SERVER)
            call = self.call_of(name, arguments)
            if name == "train":
                structured = train.train(args, arguments.get("model"), arguments.get("examples"), call, watching)
            elif name == "pretrain":
                structured = pretrain.pretrain(args, arguments.get("text"), call, watching)
            elif name == "answer":
                structured, meta = answer.answer(args, arguments.get("weights"), arguments.get("cases"), call, watching)
            else:
                structured = validate.validate(args, arguments.get("file"), call)
        except tool.Failed as e:
            return error(e.reason, {CLASS: e.cls}), bool(call and call.kept())
        except tool.Complained as e:
            return error(e.reason, {COMPLAINT: {"artifact": e.artifact, "reason": e.reason}}), bool(call and call.kept())
        except tool.Cancelled:
            raise
        except Exception as e:  # noqa: BLE001 - a fault of academia's own is the call's error, never the server's end
            return inside(name, e), bool(call and call.kept())
        result = {"content": [{"type": "text", "text": summary(name, structured)}], "structuredContent": structured,
                  "isError": False}
        if meta:
            result["_meta"] = meta
        return result, False

    def earlier(self, name, arguments, key, plain=False):
        """The task a call sent again is answered with, and how it reads, or None where it would start
        a run: the task its key already has, while it is kept (T-8); and, for a call that declares
        no tasks and carries no key, that of the same tool and the same arguments, as they were
        sent, that still works and was started so (FS-7). Neither asks whether a file named by its
        path is still there: the call is the same without it."""
        with self.lock:
            for tid in [t for t, task in self.tasks.items() if task.expired()]:
                del self.tasks[tid]
            self.by_key = {k: t for k, t in self.by_key.items() if t in self.tasks}
            if key and key in self.by_key:
                task = self.tasks[self.by_key[key]]
                return task, task.read()
            if plain and not key:
                for task in self.tasks.values():
                    if task.plain and task.name == name and task.arguments == arguments:
                        read = task.read()
                        if read["state"] == "working":
                            return task, read
        return None

    def checked(self, name, arguments, key, plain=False):
        """What earlier() answers, the paths of a call that would start a run being checked (FS-9),
        with no lock held, since that may be slow. One refused for them is looked for once more: the
        same call may have started its run meanwhile, and its file be gone since."""
        found = self.earlier(name, arguments, key, plain)
        if found is None:
            try:
                self.check_files(name, arguments)
            except tool.Failed:
                found = self.earlier(name, arguments, key, plain)
                if found is None:
                    raise
        return found

    def start(self, name, arguments, key, plain=False):
        """The task of a call, and how it reads: the one it is sent again for, where there is one now,
        or that of a new run, which is working, however fast it is to end. Both at once, so that of
        two such calls at one time one starts a run, and the other is answered it."""
        with self.lock:
            found = self.earlier(name, arguments, key, plain)
            if found is not None:
                return found
            task = Task(name, self.device_of(), arguments, plain and not key)
            self.tasks[task.id] = task
            if key:
                self.by_key[key] = task.id
            read = task.read()
            task.thread = threading.Thread(target=self.run, args=(task, arguments), daemon=True,
                                           name=f"academia-{name}-{task.id[:8]}")
            try:
                task.thread.start()
            except BaseException:
                # There is no such run, and no key is one's.
                del self.tasks[task.id]
                self.by_key = {k: t for k, t in self.by_key.items() if t != task.id}
                raise
        return task, read

    def run(self, task, arguments):
        try:
            result, kept = self.outcome(task.name, arguments, task)
            if task.cancelled():
                # Stopped while it ended: what it ended with is no one's to read (T-9).
                return
        except tool.Cancelled:
            return
        except Exception as e:  # noqa: BLE001 - a run whose thread has ended is never left working
            result, kept = inside(task.name, e), False
        task.end(result, kept)

    # --- a file of the folder in an artifact's place (FS-8, FS-9)

    def check_files(self, name, arguments):
        """Ends the call where a path given in an artifact's place may not be read, or names no file
        (FS-9). Nothing is opened, however large the files (FS-71)."""
        for argument in TOOLS[name].artifacts:
            value = arguments.get(argument)
            for one in entries(value) if isinstance(value, list) else [value]:
                if paths.named(one):
                    paths.check(self.files, one["path"])

    def copied(self, path, watching):
        """The file at `path` copied among the server's artifacts, as the artifact it is there:
        what it holds now is what the call reads (FS-71)."""
        h, size = hashlib.sha256(), 0
        with paths.opened(self.files, path) as src:
            def read():
                # Only what reads the file, so that a full disk is never called the file's fault.
                try:
                    return src.read(tool.CHUNK)
                except OSError as e:
                    paths.cannot_read(path, e)

            try:
                with temporary.mine.file(self.artifacts()) as new:
                    while chunk := read():
                        if watching.cancelled():
                            raise tool.Cancelled()
                        h.update(chunk)
                        size += len(chunk)
                        new.write(chunk)
                    new.becomes(self.artifacts() / h.hexdigest())
            except OSError as e:
                tool.fail("transient", f"the path {path} could not be kept among the server's artifacts: "
                                       f"{e.strerror or e}")
        return {"artifact": f"sha256:{h.hexdigest()}", "bytes": size}

    def with_files(self, name, arguments, watching=None):
        """The call's arguments with each file of the folder as its artifact, copied now."""
        watching = watching or tool.Watch()

        def resolved(value):
            if isinstance(value, list):
                return [resolved(v) for v in value]
            return self.copied(value["path"], watching) if paths.named(value) else value

        return {k: resolved(v) if k in TOOLS[name].artifacts else v for k, v in arguments.items()}

    def write_out(self, digest, watching):
        """The artifact copied under the folder as `out/<hex>`, and never linked: what is done to
        that file changes no artifact (FS-8). One that is there and holds the artifact's bytes, as
        a file of its own, is kept, and anything else replaced. False where the server holds none.
        Where the call is cancelled it stops, and raises Cancelled: no part of a file is left."""
        held = self.artifacts() / digest
        if not held.is_file():
            return False
        out = Path(self.files) / "out"
        out.mkdir(exist_ok=True)
        dest = out / digest
        if not holds(dest, digest, watching):
            with temporary.mine.file(out, watching.look) as new, open(held, "rb") as f:
                for chunk in watching.chunks(f):
                    new.write(chunk)
                new.becomes(dest)
        return True

    def with_paths(self, structured, watching):
        """A result's structured content with each artifact it names also written under the folder,
        as `out/<hex>`, and named there as `path` (FS-8). A server with no folder answers it as it
        is. An artifact that cannot be written there is still the server's: it is named with no
        `path`, and standard error says why. Raises Cancelled where the call is."""
        if self.files is None:
            return structured

        def walk(value):
            if isinstance(value, list):
                return [walk(v) for v in value]
            if not isinstance(value, dict):
                return value
            digest = tool.artifact_of(value)
            if digest is None:
                return {k: walk(v) for k, v in value.items()}
            try:
                return dict(value, path=f"out/{digest}") if self.write_out(digest, watching) else value
            except OSError as e:
                print(f"academia serve: the artifact sha256:{digest} could not be written to out/{digest} under "
                      f"the server's folder: {e}", file=sys.stderr, flush=True)
                return value

        return walk(structured)

    # --- a run by its key (FS-4 to FS-6)

    def keyed(self, name, arguments):
        """`view` or `cancel` of the run `arguments` names: its result, as MCP carries it."""
        other = next((a for a in arguments if a != "run"), None)
        if other is not None:
            return error(f"{name} takes no argument {other}: it takes run", {CLASS: "underspecified"})
        key = arguments.get("run")
        if not isinstance(key, str) or not key:
            return error(f"{name} needs run: the key a call of train, pretrain or answer was answered with",
                         {CLASS: "underspecified"})
        task = self.task(key)
        if task is None:
            return error(f"no run {key}: this server keeps no run of that key. A run is kept for a day after it "
                         "ends, and not across a restart of the server", {CLASS: "underspecified"})
        if name == "cancel":
            task.cancel(ended=False)
        doc = dict({"run": key}, **task.read())
        if name == "cancel":
            doc = {"run": key, "state": doc["state"]}
        said = doc.get("status") or (doc.get("error") or {}).get("message") or ""
        text = f"the run {key} is {doc['state']}" + (f": {said}" if said else "")
        if doc["state"] == "completed":
            text = f"the run {key} is completed: " + summary(task.name, doc.get("result") or {})
        out = {"content": [{"type": "text", "text": text}], "structuredContent": doc, "isError": False}
        result = task.result
        if doc["state"] == "completed" and result and result.get("_meta"):
            # What else the call would have been answered with, such as its device (FS-45).
            out["_meta"] = result["_meta"]
        return out

    def task(self, tid):
        with self.lock:
            return self.tasks.get(tid)

    def stop(self, wait=RUNS_END):
        """Every run stopped, and given `wait` seconds in all to remove its scratch files: the
        server is ending. Asked again, it stops those started since, and waits no longer than it
        was to at first."""
        with self.lock:
            tasks = list(self.tasks.values())
            if self.stopped is None:
                self.stopped = time.monotonic() + wait
        for t in tasks:
            t.cancel(ended=False)
        for t in tasks:
            if t.thread is not None:
                t.thread.join(max(0.0, self.stopped - time.monotonic()))


# --- MCP


def declares_tasks(params):
    meta = (params or {}).get("_meta") or {}
    caps = meta.get(CAPABILITIES) or {}
    return isinstance(caps, dict) and TASKS in (caps.get("extensions") or {})


OLDER = "2025-06-18"


def names_both_revisions():
    """The error -32022 names both revisions this server speaks (TOOLS.md, T-3 and T-14).
    The SDK answers the revision before, opened with `initialize`, and lists only the modern
    ones among `data.supported`: the one place it builds that list for a request in a version
    it does not speak is given the older revision too. Where the SDK is not as this was written
    against (mcp 2.3.0), nothing is changed, and the list is the SDK's."""
    try:
        import mcp.shared.inbound as inbound
        real = inbound.UnsupportedProtocolVersionErrorData
        if getattr(real, "academia_both", False):
            return

        def both(*, supported, requested):
            return real(supported=[*supported, *(v for v in (OLDER,) if v not in supported)], requested=requested)

        both.academia_both = True
        both.model_validate = real.model_validate
        inbound.UnsupportedProtocolVersionErrorData = both
    except Exception as e:  # noqa: BLE001 - the SDK's own list is no fault of a call
        temporary.messages.say("academia serve: the error -32022 lists the SDK's versions alone: "
                               f"{type(e).__name__}: {e}")


def server_of(academia):
    """The MCP server: the SDK's low-level one, with the tools, the resources and the tasks' two
    methods."""
    names_both_revisions()
    import anyio
    import mcp_types as types
    from mcp.server.lowlevel import Server
    from mcp.shared.exceptions import MCPError

    files = academia.files is not None
    resources = served.resources()

    async def in_thread(work, *args):
        # A request that is cancelled, as when the server ends, does not wait for the thread.
        return await anyio.to_thread.run_sync(work, *args, abandon_on_cancel=True)

    async def list_resources(ctx, params):
        return {"resultType": "complete", "ttlMs": 0, "cacheScope": "public",
                "resources": [{"uri": uri, "name": r["name"], "mimeType": r["mimeType"]}
                              for uri, r in resources.items()]}

    async def read_resource(ctx, params):
        r = resources.get(str(params.uri))
        if r is None:
            raise MCPError(INVALID_PARAMS, f"no resource {params.uri}: academia serve has {', '.join(resources)}")
        return {"resultType": "complete", "ttlMs": 0, "cacheScope": "public",
                "contents": [{"uri": str(params.uri), "mimeType": r["mimeType"], "text": r["text"]}]}

    def described(t):
        return t.description + (NO_TASKS if t.task else "") + (WITH_FILES if files else "")

    async def list_tools(ctx, params):
        # The tools are the same for every caller and as long as the server runs.
        return {"resultType": "complete", "ttlMs": 0, "cacheScope": "public",
                "tools": [{"name": t.name, "description": described(t), "inputSchema": schema(t.name, files)}
                          for t in TOOLS.values()]
                         + [{"name": name, "description": said, "inputSchema": RUN_ARGUMENT}
                            for name, said in RUN_TOOLS.items()]}

    async def call_tool(ctx, params):
        try:
            return await called(ctx, params)
        except MCPError:
            raise
        except Exception as e:  # noqa: BLE001 - a fault of academia's own is the call's error (FS-66)
            return dict(inside(params.name, e), resultType="complete")

    async def called(ctx, params):
        name, arguments = params.name, params.arguments or {}
        if name in RUN_TOOLS:
            return dict(academia.keyed(name, arguments), resultType="complete")
        t = TOOLS.get(name)
        if t is None:
            raise MCPError(INVALID_PARAMS, f"no tool {name}: academia serve has {', '.join([*TOOLS, *RUN_TOOLS])}")
        # What the arguments alone show to be wrong is refused here, before a run or a task exists
        # and before anything is opened, to a client that declares tasks as to one that does not
        # (FS-3). So is a file of the server's folder that may not be read, or is none (FS-8,
        # FS-9), but where a call sent again is answered the run it has (T-8, FS-7). A file is
        # copied later, where the call or its run reads it (FS-71).
        try:
            options(name, arguments)
            if t.task:
                key = ((ctx.params or {}).get("_meta") or {}).get(KEY)
                key = key if isinstance(key, str) and key else None
                plain = not declares_tasks(ctx.params)
                found = await in_thread(academia.checked, name, arguments, key, plain)
                # Not in the thread, which goes on where the request is cancelled: no run is
                # started that no one is told of.
                task, read = found or academia.start(name, arguments, key, plain)
            else:
                await in_thread(academia.check_files, name, arguments)
        except tool.Failed as e:
            return dict(error(e.reason, {CLASS: e.cls}), resultType="complete")
        if not t.task:
            # A short call ends in the call, in a thread: the server goes on answering.
            result, _ = await in_thread(academia.outcome, name, arguments)
            return dict(result, resultType="complete")
        if plain:
            # A client that keeps no tasks is given the run by its key, at once (FS-4): the run
            # goes on here as a task's does, read with `view` and stopped with `cancel`.
            doc = dict({"run": task.id}, **read)
            text = (f"{name} runs as the run {task.id}, {doc['state']}"
                    + (f": {doc['status']}" if doc.get("status") else "")
                    + f". Read it with view, {{\"run\": \"{task.id}\"}}, until its state is no longer working; "
                      "stop it with cancel.")
            return {"content": [{"type": "text", "text": text}], "structuredContent": doc, "isError": False,
                    "resultType": "complete"}
        return dict(task.wire(), resultType="task")

    def task_of(ctx):
        tid = (ctx.params or {}).get("taskId")
        task = academia.task(tid) if isinstance(tid, str) else None
        if task is None:
            raise MCPError(INVALID_PARAMS, f"no task {tid}")
        return task

    async def get_task(ctx, params):
        return task_of(ctx).wire()

    async def cancel_task(ctx, params):
        task_of(ctx).cancel()
        return {}

    server = Server("academia", version=__version__, instructions=INSTRUCTIONS,
                    on_list_tools=list_tools, on_call_tool=call_tool,
                    on_list_resources=list_resources, on_read_resource=read_resource)
    server.extensions[TASKS] = {}
    server.add_request_handler("tasks/get", types.RequestParams, get_task)
    server.add_request_handler("tasks/cancel", types.RequestParams, cancel_task)
    return server


def end(academia, status, wait=RUNS_END):
    """Ends the server's process with `status`, once its runs are stopped and what it wrote is out.
    Not by returning: Python would wait for a request's thread, such as one that judges a large
    file. Another SIGTERM changes nothing from here on."""
    try:
        for name in (signal.SIGTERM, signal.SIGINT):
            signal.signal(name, signal.SIG_IGN)
        # What still waits for the first line, where the server ended before it was written.
        with contextlib.suppress(OSError, ValueError):      # its reader has gone
            temporary.messages.release()
        academia.stop(wait)
        # Nothing temporary is made from here on, and what there is goes, with its locks (FS-70).
        # In a thread, since nothing else ends the removal of a large file in time.
        removing = threading.Thread(target=temporary.mine.end, daemon=True)
        removing.start()
        removing.join(REMOVED)
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (OSError, ValueError):   # its reader has gone
                pass
    finally:
        os._exit(status)


def serve_stdio(academia):
    import anyio
    from mcp.server.stdio import stdio_server

    async def main():
        server = server_of(academia)
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    status = 1
    try:
        # Until standard input closes (T-13). The transport writes out each answer it was given,
        # and flushes it, before this returns.
        anyio.run(main)
        status = 0
    except KeyboardInterrupt:
        status = 130
    except Exception:  # noqa: BLE001 - told, and the server ends below
        traceback.print_exc(file=sys.stderr)
    finally:
        end(academia, status, STARTED_RUNS_END)


# --- the artifact routes (T-12), beside /mcp


def routes(academia):
    from starlette.responses import FileResponse, Response
    from starlette.routing import Route

    async def artifact(request):
        digest = request.path_params["digest"]
        if not tool.is_hex(digest):
            return Response(f"{digest} is no SHA-256 digest in hexadecimal\n", status_code=400)
        path = academia.artifacts() / digest
        if request.method in ("GET", "HEAD"):
            if not path.is_file():
                return Response(status_code=404)
            return FileResponse(path, media_type="application/octet-stream")
        # PUT: stored under its digest once whole, and not at all when the body is not that digest's.
        h = hashlib.sha256()
        with temporary.mine.file(path.parent) as new:
            async for chunk in request.stream():
                h.update(chunk)
                new.write(chunk)
            if h.hexdigest() != digest:
                return Response(f"the body's SHA-256 is {h.hexdigest()}, not {digest}: nothing was stored\n",
                                status_code=400)
            new.becomes(path)
        return Response(status_code=204)

    return [Route(PATH + "/artifacts/{digest}", artifact, methods=["GET", "HEAD", "PUT"])]


def listening(host, port):
    """A socket bound to the address: with the port 0, to one the system chose."""
    sock = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
    except OSError:
        sock.close()
        raise
    return sock


def serves(academia, at, port):
    """Says that the server answers, on the first line it writes: its address and its device (FS-62).
    What it had to say before comes after it."""
    temporary.messages.release(
        f"academia serve: MCP at http://{at}:{port}{PATH}, the device {academia.device}, "
        f"artifacts and state under {academia.state}" + (f", files under {academia.files}" if academia.files else ""))


def serve_http(academia, host, sock):
    import uvicorn

    port = sock.getsockname()[1]
    at = f"[{host}]" if ":" in host else host

    class Server(uvicorn.Server):
        async def startup(self, *args, **kw):
            await super().startup(*args, **kw)
            if self.started:
                serves(academia, at, port)

        async def shutdown(self, *args, **kw):
            # The runs first, so that none outlives the server, whatever its requests do.
            academia.stop()
            await super().shutdown(*args, **kw)

    app = server_of(academia).streamable_http_app(streamable_http_path=PATH, host=host, stateless_http=True,
                                                  custom_starlette_routes=routes(academia))
    server = Server(uvicorn.Config(app, host=host, port=port, log_level="warning",
                                   timeout_graceful_shutdown=REQUESTS_END))
    status = 1
    try:
        server.run(sockets=[sock])
        status = 0 if server.started else 1
    except SystemExit as e:
        status = e.code if isinstance(e.code, int) else 0
    except KeyboardInterrupt:
        status = 130
    except Exception:  # noqa: BLE001 - told, and the server ends below
        traceback.print_exc(file=sys.stderr)
    finally:
        # Within 5 seconds of SIGTERM.
        end(academia, status)


def address(text):
    """(host, port) of `<host>:<port>`, or of a port alone on every address."""
    host, _, port = text.rpartition(":")
    if not port.isdigit() or int(port) > 65535:
        raise ValueError(f"--http {text}: give <host>:<port>")
    return host.strip("[]") or "0.0.0.0", int(port)


@contextlib.contextmanager
def begun(**given):
    """The server that begins, once it has removed what others left, and before it answers (FS-70).
    What it made itself goes where it ends as it begins; end() sees to that once it serves. At an
    endpoint what it has to say waits for its first line (FS-62), or for its end before that."""
    # What another academia gave the process that started this one to hold is none of its calls'.
    os.environ.pop(temporary.ENV, None)
    if given.get("http"):
        temporary.messages.hold()
    try:
        academia = Academia(**given)
        academia.clean_up()
        yield academia
    finally:
        try:
            temporary.messages.release()
        finally:
            temporary.mine.end()


def main(argv):
    p = argparse.ArgumentParser(prog="academia serve",
                                description="An MCP server whose tools are train, pretrain, answer, validate, view and "
                                            "cancel.")
    p.add_argument("--http", metavar="ADDRESS", default=None,
                   help="serve Streamable HTTP at <host>:<port> under /mcp, in place of standard input and output")
    p.add_argument("--state", metavar="DIRECTORY", default=None,
                   help="at an endpoint: where artifacts are kept, and each run's checkpoint")
    p.add_argument("--device", default=None,
                   help=f"at an endpoint: the device of every run, cpu or {backend.DEVICE} "
                        f"(default {backend.DEVICE} where the host has one, else cpu)")
    p.add_argument("--files", metavar="DIRECTORY", default=None,
                   help="at an endpoint: a folder of this host; where an argument takes an artifact it then also "
                        "takes {\"path\": <a file of the folder>}, and each artifact a result names is also "
                        "written there under out/")
    args = p.parse_args(argv)
    if args.files is not None and args.http is None:
        # A started server is given no folder: what its client sends for an input is an artifact.
        p.error("--files is the folder of a server at an endpoint: give it beside --http")
    if args.files is not None and not os.path.isdir(args.files):
        p.error(f"--files {args.files}: no such directory")
    if args.device is not None and args.device != "cpu" and not re.fullmatch(rf"{backend.BACKEND}:\d+", args.device):
        p.error(f"--device {args.device}: this image computes on cpu or on a device of {backend.BACKEND}, "
                f"such as {backend.DEVICE}")
    if args.http is None:
        if args.device is not None:
            p.error("--device is the device of a server at an endpoint: give it beside --http")
        with begun(state=args.state) as academia:
            return serve_stdio(academia)
    # Ended at any time from here on: as a container's first process, which a SIGTERM with no
    # handler leaves running, and once uvicorn, which has its own while it serves, has ended.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        host, port = address(args.http)
        sock = listening(host, port)
    except ValueError as e:
        p.error(str(e))
    except OSError as e:
        p.error(f"--http {args.http}: {e.strerror or e}")
    if args.state is not None:
        os.makedirs(args.state, exist_ok=True)
    with begun(http=True, state=args.state, device=args.device, files=args.files) as academia:
        return serve_http(academia, host, sock)
