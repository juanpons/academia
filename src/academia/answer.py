"""The tool `answer` of `academia serve` (FS-40 to FS-46), a call that judges (TOOLS.md, T-17): given
weights and cases, it loads the weights' `model.gguf` once, in academia's completer, and answers
each case greedily. Judging an answer is the caller's.

The call, in order, so that it answers every case or none:

- **the device** (FS-45): the first GPU a started server's resources file lists, else the CPU, with
  as many threads as the whole number of its processors; at an endpoint the server's own. The
  CUDA image holds no GPU build of the completer, and refuses a GPU here (FS-46);
- **the cases' shape**, every line read (FS-44), and **the weights**, unpacked (FS-43);
- **the prompts**: every case laid out through the weights' chat template, thinking off, by a
  child process that ends before the model is loaded, so that this server never holds
  Transformers, nor a host the two at once (FS-41, FS-44);
- **the completer**, which says once it has loaded the model, and is then given one prompt at a
  time. Where it cannot load the model, or says before its first answer that it can make no
  context for it, the call ends `capability`, on the CPU and on a GPU alike, and never with an
  answer on the CPU in a GPU's place; any other end of it, once the model is loaded, ends the call
  `transient` (FS-46, FS-69), but one at the container's memory limit (FS-68). It runs in a session of its
  own, which a cancelled call kills (FS-42)."""
import json
import math
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from academia import backend, cgroup, ending, files, temporary, tool
from academia import examples as ex

MAX_TOKENS = 2048
CPU_PROGRAM = "academia-complete"
SYCL_PROGRAM = "academia-complete-sycl"
# What the completer writes: once it has loaded the model, and where it finds no device.
READY = b"ready\n"
COMPLETER = "the completer"
# How long a completer that has stopped answering is given to end by itself, so that how it ended
# is known, before it is killed.
ENDS = 10
NO_DEVICE = "academia-complete: no SYCL device"
# The status it exits with where no context could be made for a prompt.
NO_CONTEXT = 4
# The pinned Intel runtime the SYCL build loads, given to that process alone: the image's own
# environment stays as it is, so PyTorch loads what it loaded before.
SYCL_LIBS = "/opt/academia/venv/lib"
ALL_LAYERS = 999
# The threads of a started server whose resources file gives no processors (FS-45).
CPU_THREADS = 4
DEVICE = "academia/device"
LAID = "laid.json"
# The parts of a call that `test_end` may end, the completer's own among them, which it ends itself.
COMPLETER_PARTS = ("completer-loading", "completer-context", "completer-answer")
PARTS = (ending.SERVER, "layout", *COMPLETER_PARTS)


def add_arguments(p):
    """It takes no option but those for tests: what it reads are its two artifacts."""
    tool.add_test_arguments(p)
    ending.add_argument(p, *PARTS)


# --- the device


def device_of(call):
    """{"device", "gpuKind", "threads"} of the call (FS-45)."""
    if call.device is not None:
        if call.device != "cpu":
            return {"device": call.device, "gpuKind": None, "threads": None}
        return {"device": "cpu", "gpuKind": None, "threads": processors()}
    if call.gpus:
        first = call.gpus[0] if isinstance(call.gpus[0], dict) else {}
        kind = first.get("kind")
        return {"device": backend.DEVICE, "gpuKind": kind if isinstance(kind, str) else None, "threads": None}
    cpus = call.cpus
    given = isinstance(cpus, (int, float)) and not isinstance(cpus, bool) and math.isfinite(cpus)
    return {"device": "cpu", "gpuKind": None, "threads": max(1, int(cpus)) if given else CPU_THREADS}


def processors():
    """The processors this process may run on."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:   # not Linux
        return os.cpu_count() or 1


def gpu_name(dev):
    return dev["gpuKind"] or dev["device"]


def program_for(dev):
    """The completer's build for the device: the CUDA image has none for a GPU (FS-46)."""
    if dev["device"] == "cpu":
        program = shutil.which(CPU_PROGRAM)
        if not program:
            tool.fail("capability", f"there is no {CPU_PROGRAM} in the image")
        return program
    program = shutil.which(SYCL_PROGRAM)
    if not program:
        tool.fail("capability", f"the GPU given ({gpu_name(dev)}) cannot be used to answer: this image answers on "
                                "the CPU alone")
    return program


# --- the cases


def whole(value):
    return isinstance(value, int) and not isinstance(value, bool)


def item_problem(item):
    """Why a case's item cannot be answered, or None (FS-44). Its messages are judged as `train`
    judges an example's, but the last may be any role's."""
    if not isinstance(item, dict):
        return "its item is not a JSON object"
    if "messages" not in item:
        return "its item holds no messages"
    why = ex.messages_problem(item["messages"])
    if why:
        return why
    if "seed" in item and not whole(item["seed"]):
        return f"its seed is {json.dumps(item['seed'])[:80]}, not a whole number"
    return None


def read_cases(data):
    """The cases of the artifact's bytes: ([{"line", "case", "messages"}], None), or (None, the
    reason of the complaint about the first line that is none) (FS-44)."""
    lines = data.split(b"\n")
    if not lines[-1]:
        lines.pop()     # what follows the last line's end
    out, seen = [], {}
    for n, raw in enumerate(lines, 1):
        try:
            doc = json.loads(raw.decode("utf-8"))
        except UnicodeDecodeError:
            return None, f"line {n}: it is not UTF-8"
        except (ValueError, RecursionError) as e:
            return None, f"line {n}: it is not JSON: {e}"
        number = doc.get("case") if isinstance(doc, dict) else None
        if not whole(number) or number < 1:
            return None, f"line {n}: it is not {{\"case\", \"item\"}}, its case a whole number of at least 1"
        where = f"line {n}, case {number}: "
        if set(doc) != {"case", "item"}:
            return None, where + "it is not {\"case\", \"item\"}"
        if number in seen:
            return None, where + f"line {seen[number]} names that case too"
        why = item_problem(doc["item"])
        if why:
            return None, where + why
        seen[number] = n
        out.append({"line": n, "case": number, "messages": doc["item"]["messages"]})
    return (out, None) if out else (None, "the cases hold no case")


# --- the call


def answer(args, weights, cases, call, watching=None):
    """One call of the tool: (the result's `structuredContent`, its `_meta`)."""
    watching = watching or tool.Watch()
    weights, cases = tool.artifact_of(weights), tool.artifact_of(cases)
    dev = device_of(call)
    program = program_for(dev)
    read, why = read_cases(call.path(cases).read_bytes())
    if why:
        tool.complain(cases, why)
    with call.working(watching) as work:
        try:
            # The completer reads model.gguf, and the child the tokenizer: never the tensors.
            hf, _, model = files.read_artifact(call.path(weights), work / "weights", tensors=False,
                                               look=watching.look)
        except ValueError as e:
            tool.complain(weights, str(e))
        if model is None:
            tool.complain(weights, "the weights artifact holds no model.gguf")
        prompts = laid_out(work, hf, weights, cases, read, watching, args.test_end)
        out = []
        completer = Completer(program, model, dev, watching, args.test_end)
        try:
            completer.load()
            print(f"academia answer: model.gguf loaded on {dev['device']}", file=sys.stderr, flush=True)
            for n, (case, text) in enumerate(zip(read, prompts, strict=True), 1):
                out.append({"case": case["case"], "answer": completer.complete(text)})
                watching.progress(f"case {n} of {len(read)}")
        finally:
            completer.close()
        return {"answers": out}, {DEVICE: dev}


def laid_out(work, hf, weights, cases, read, watching, test_end=None):
    """Each case's prompt, laid out by a child process (below)."""
    job = {"hf": str(hf), "work": str(work), "weights": weights, "cases": cases, "read": read,
           "test_end": test_end}
    (work / "job.json").write_text(json.dumps(job), encoding="utf-8")
    kills = cgroup.oom_kills()
    code = tool.run([sys.executable, "-m", "academia.answer", str(work / "job.json")], watching)
    tool.ended(work, code, "the process that lays the cases out", kills)
    return json.loads((work / LAID).read_text(encoding="utf-8"))


# --- the completer


def failure(dev, loaded, answered, status, tail):
    """(class, reason) of a completer that ended before it answered a prompt: on the device `dev`,
    with the status `status`, or None where it did not end by itself and was killed, its model
    loaded or not, after `answered` answers, its standard error ending with `tail` (FS-69).

    What keeps the model from being used on the device is `capability`, on a GPU and on the CPU
    alike: it could not be loaded, however that ended, or the completer says, before its first
    answer, that it can make no context for it, without which it is of no use there. Nothing says
    what caused any other end, and it is `transient`."""
    said = " / ".join([line for line in tail.splitlines() if line.strip()][-3:])
    cpu = dev["device"] == "cpu"
    where = "the CPU" if cpu else f"the GPU given ({gpu_name(dev)})"
    how = "did not end by itself, and was stopped" if status is None else f"ended with the status {status}"
    if not cpu and not loaded and NO_DEVICE in tail:
        return "capability", f"no SYCL device was found for {where}"
    did = ("the model could not be loaded" if not loaded
           else "no context could be made for the model" if status == NO_CONTEXT and not answered else None)
    if did:
        return "capability", f"{did} on {where}: {CPU_PROGRAM if cpu else SYCL_PROGRAM} {how}: {said}"
    return "transient", f"{COMPLETER} {how}, after {answered} answers: {said}"


class Completer:
    """academia's completer (complete.cpp) with the model loaded once: each prompt sent on its
    standard input, each completion read back; its standard error, llama.cpp's log, is passed
    through, and its end kept."""

    def __init__(self, program, model, dev, watching, test_end=None):
        self.dev, self.watching = dev, watching
        self.loaded, self.answered = False, 0
        argv, env = [program, "-m", str(model)], None
        if dev["device"] == "cpu":
            argv += ["--threads", str(dev["threads"])]
        else:
            argv += ["--gpu-layers", str(ALL_LAYERS), "--gpu", dev["device"].rpartition(":")[2]]
            env = dict(os.environ)
            env["LD_LIBRARY_PATH"] = ":".join([SYCL_LIBS, *filter(None, [env.get("LD_LIBRARY_PATH")])])
        if any(ending.asked(test_end, part) for part in COMPLETER_PARTS):
            argv += ["--test-end", test_end]
        self.tail = b""
        self.kills = cgroup.oom_kills()
        self.proc = temporary.start(argv, watching.keep, env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, start_new_session=True)
        # A cancel kills the process named here; one that came before it was named is seen next.
        watching.proc = self.proc
        self.reader = threading.Thread(target=self.pass_on, daemon=True)
        self.reader.start()
        if watching.cancelled():
            self.close()
            raise tool.Cancelled()

    def pass_on(self):
        out = getattr(sys.stderr, "buffer", None)
        for line in self.proc.stderr:    # whole lines, so that the server's own stay whole too
            self.tail = (self.tail + line)[-8192:]
            if out is not None:
                out.write(line)
                out.flush()

    def load(self):
        """Waits until the model is loaded."""
        if self.proc.stdout.readline() != READY:
            self.failed()
        self.loaded = True

    def complete(self, text):
        """What the model completes from `text`: greedily, until it ends its turn or MAX_TOKENS
        tokens (FS-41)."""
        data = text.encode("utf-8")
        try:
            self.proc.stdin.write(f"{len(data)} {MAX_TOKENS}\n".encode() + data)
            self.proc.stdin.flush()
        except OSError:
            self.failed()
        head = self.proc.stdout.readline()
        if not head.endswith(b"\n"):
            self.failed()
        size = int(head)
        got = self.proc.stdout.read(size)
        if len(got) != size:
            self.failed()
        self.answered += 1
        return got.decode("utf-8", "replace")

    def failed(self):
        """Raises why the completer ended before it answered. What shows that it has is the end of
        what it writes, which comes before its own: it is waited for, so that its status is its
        own, and never that of a kill of academia's."""
        try:
            status = self.proc.wait(timeout=ENDS)
        except subprocess.TimeoutExpired:
            status = self.proc.poll()
            if status is None:
                tool.kill(self.proc)
        self.reader.join(timeout=5)
        if self.watching.cancelled():
            raise tool.Cancelled()
        tool.check_memory(COMPLETER, status, self.kills)
        tool.fail(*failure(self.dev, self.loaded, self.answered, status, self.tail.decode("utf-8", "replace")))

    def close(self):
        """The completer ended: nothing more is asked of it."""
        if self.proc.poll() is None:
            tool.kill(self.proc)
        self.reader.join(timeout=5)
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            try:
                stream.close()
            except OSError:
                pass


# --- the child: the cases laid out


def lay_out(job):
    """Every case as the prompt the weights' chat template makes of it (FS-41); a complaint about
    the weights where their template is none that can be used, before any case is laid out
    (FS-43), and about the first case it cannot lay out (FS-44)."""
    ending.here(job["test_end"], "layout")
    try:
        tokenizer = files.tokenizer_of(job["hf"])
        files.check_template(tokenizer)
    except ValueError as e:     # the files' fault, and nothing else's
        tool.complain(job["weights"], f"it is not a weights artifact that can be answered with: {e}")
    out = []
    for case in job["read"]:
        try:
            text = ex.render(tokenizer, case["messages"], generation=True)
            text.encode("utf-8")
        except Exception as e:  # noqa: BLE001 - what is no fault of what was given is raised again
            if not files.fault_of_data(e):
                raise
            tool.complain(job["cases"], f"line {case['line']}, case {case['case']}: the weights' chat template "
                                        f"cannot lay it out: {e}")
        out.append(text)
    return out


def child(path):
    job = json.loads(Path(path).read_text(encoding="utf-8"))
    work = Path(job["work"])
    try:
        laid = lay_out(job)
    except (tool.Failed, tool.Complained) as e:
        tool.mark(work, e)
        return 1
    (work / LAID).write_text(json.dumps(laid), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(child(sys.argv[1]))
