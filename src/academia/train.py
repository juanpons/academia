"""The tool `train` of `academia serve` (FS-16 to FS-25, FS-33 to FS-39): LoRA on a model's weights from
training examples, the adapter merged into the base, answered as a weights artifact. It reads the
artifacts its call names and writes the one it makes as files (academia.tool), each streamed to or
from a file under its scratch folder.

The run, in order: what it was given, one weights artifact as `model` and a list of examples
that is not empty (FS-3); the device (FS-22, FS-23); every example checked before any step
(FS-17); the checkpoint, resumed only if made by the same options, base and examples (FS-25); the
steps; the merge, the GGUF, which is read back (FS-38, FS-39), and the result. Everything that loads PyTorch, which is the examples' check,
the steps and the merge, runs in a child process that ends before llama.cpp's converter, which
loads it again, starts: a container holds one PyTorch at a time.

After every step on a GPU the child frees its backend's cache (FS-33). Before each step it reads
its container's memory, and ends the call `budget` at 90% of the limit (FS-35). The parent, which
holds no PyTorch, ends the call `capability` when a step has not finished step_timeout seconds
after it began (FS-34). `trial` trains the longest sequences once each, merges and converts, and
answers a report in place of weights (FS-36, FS-37). The child appends each step it trained, for
the run's status (FS-24); a failure is an exception, which the server answers as an error result."""
import json
import os
import random
import shutil
import sys
import tarfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from academia import __version__, backend, cgroup, ending
from academia import examples as ex
from academia import files, gguf, tool

TARGETS = "q_proj,k_proj,v_proj,o_proj"
NO_GPU = "no GPU given: give the server one, or the call the device cpu"
# The options a checkpoint must have been made with to be resumed, in the order they are compared,
# before the base and the examples (FS-25). What changes nothing a run trains is not among them:
# how often the checkpoint is written, and how long a step may take, so that a run ended by its
# step's limit goes on under a longer one. Nor is any test_ argument.
COMPARED = ("rank", "alpha", "targets", "lr", "epochs", "steps", "seed", "max_seq_len", "gguf_type", "device")
RUN = "run.json"
STATE = "state.pt"
# The step the child has begun, which the parent reads once a second (FS-34).
STEP = "step.json"
STEP_TIMEOUT = 600
# The parts of a training call that `test_end` may end.
PARTS = ("server", "training", "converter", "quantizer")
# The share of the container's memory limit at which the guard ends the call (FS-35).
GUARD = 0.9


@dataclass
class Options:
    rank: int
    alpha: int
    targets: list
    lr: float
    epochs: int
    steps: int | None
    seed: int
    max_seq_len: int
    checkpoint_every: int
    gguf_type: str | None
    device: str | None
    test_exit_after_step: int | None
    step_timeout: int = STEP_TIMEOUT
    trial: int | None = None
    test_stall_at_step: int | None = None
    test_held_mib: str | None = None
    test_gguf_extra_layer: bool = False
    test_end: str | None = None

    @staticmethod
    def of(args):
        return Options(
            rank=args.rank, alpha=args.alpha if args.alpha is not None else 2 * args.rank,
            targets=[t for t in args.targets.split(",") if t], lr=args.lr, epochs=args.epochs, steps=args.steps,
            seed=args.seed, max_seq_len=args.max_seq_len, checkpoint_every=args.checkpoint_every,
            gguf_type=args.gguf_type, device=args.device, test_exit_after_step=args.test_exit_after_step,
            step_timeout=args.step_timeout, trial=args.trial,
            test_stall_at_step=args.test_stall_at_step, test_held_mib=args.test_held_mib,
            test_gguf_extra_layer=args.test_gguf_extra_layer, test_end=args.test_end)


def add_arguments(p):
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=None, help="default 2 x rank")
    p.add_argument("--targets", default=TARGETS)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--steps", type=int, default=None, help="steps in all, in place of --epochs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--checkpoint-every", type=int, default=50)
    p.add_argument("--gguf-type", default=None, help="default the base's")
    p.add_argument("--device", default=None,
                   help="cpu, to train on the CPU where the server was given no GPU; at an endpoint, the "
                        "server's own device or nothing")
    p.add_argument("--test-exit-after-step", type=int, default=None, help=argparse_suppress())
    p.add_argument("--step-timeout", type=int, default=STEP_TIMEOUT,
                   help=f"seconds a step may take before the run ends; 0 for none (default {STEP_TIMEOUT})")
    p.add_argument("--trial", type=int, default=None, metavar="N",
                   help="a trial run: N steps on the N longest sequences, then the merge and the GGUF, "
                        "reported in place of weights")
    p.add_argument("--test-stall-at-step", type=int, default=None, help=argparse_suppress())
    p.add_argument("--test-held-mib", default=None, help=argparse_suppress())
    p.add_argument("--test-gguf-extra-layer", action="store_true", help=argparse_suppress())
    tool.add_test_arguments(p)
    ending.add_argument(p, *PARTS)


def argparse_suppress():
    import argparse
    return argparse.SUPPRESS


def device(o, call):
    """The device to train on (FS-22, FS-23). A started server's: from /run/tool/resources.json and
    `device`, device 0 of the image's backend for a GPU of any kind. At an endpoint: the server's
    own, and a `device` that names another ends the call, naming both. The call ends `capability`
    when there is none it can use, before any device is touched."""
    if call.device is not None:
        if o.device is not None and o.device != call.device:
            tool.fail("capability", f"the device {o.device} was asked of a server that trains on {call.device}: "
                                    f"give no device, or call a server started with --device {o.device}")
        return call.device
    gpus = call.gpus or []
    if len(gpus) > 1:
        tool.fail("capability", f"{len(gpus)} GPUs given; academia trains on one")
    if o.device not in (None, "cpu") and not (gpus and o.device == backend.DEVICE):
        tool.fail("capability", f"the device {o.device}: a started server trains on the one GPU it is given, "
                                f"{backend.DEVICE}, or on cpu where it is given none" + ("" if gpus else f": {NO_GPU}"))
    if not gpus and o.device is None:
        tool.fail("capability", NO_GPU)
    if gpus and o.device == "cpu":
        tool.fail("capability", "the device cpu with a GPU given: academia trains on the GPU it is given")
    return backend.DEVICE if gpus else "cpu"


def unseen(torch, dev, call):
    """Ends the call `capability` when `dev` is the backend's and the backend sees no device,
    naming the GPU's kind, or the server's device at an endpoint, and the backend (FS-22)."""
    if dev != "cpu" and not backend.seen(torch):
        gpus = call.gpus or [{}]
        tool.fail("capability", backend.unseen_reason(gpus[0].get("kind") if call.device is None else call.device))


def option_problem(o):
    """What no run can be trained with, whatever its inputs, or None."""
    if o.rank < 1:
        return f"rank {o.rank}: it must be at least 1"
    if not o.targets:
        return "targets names no module"
    return None


def matches(targets, modules):
    """Whether LoRA adapts any of the model's `modules`, by their full names, as PEFT reads a list
    of targets: a target is a module's whole name, or its last parts."""
    return any(m == t or m.endswith("." + t) for m in modules for t in targets)


def inputs(model, examples):
    """(weights digest, [example digests]) of the call, whose arguments' types the server has
    checked (FS-3)."""
    rest = tool.artifacts_of(examples)
    if not rest:
        tool.fail("capability", "train was given no training examples: give them as examples")
    return tool.artifact_of(model), rest


def checked_examples(call, digests, tokenizer, o):
    """Every example read, and laid out as its sequences, one for each answer (FS-67), before any
    step (FS-17): the first that is not a training example, or has a sequence that cannot be laid
    out or is longer than max_seq_len, is complained about and the call ends. The reason names
    the answer, as `message <i>`, where the example's shape is good. An item that is one JSON
    document is one example; any other is JSON Lines, an example a line, blank lines skipped, and
    a complaint about one of its lines names it (FS-18).

    (how many examples were read, their sequences, those over the limit). In a trial run a
    sequence over max_seq_len is set aside, listed with its item, its line, its answer's number
    and its tokens, in place of the complaint (FS-37)."""
    count, out, over = 0, [], []
    for d in digests:
        for where, messages, why in ex.judged(call.path(d).read_bytes()):
            if why:
                tool.complain(d, why)
            count += 1
            for i in ex.answers(messages):
                at = f"{where}message {i}: "
                try:
                    prompt, learnt = ex.sequence(tokenizer, messages, i)
                except Exception as e:  # noqa: BLE001 - what is no fault of what was given is raised again
                    if not files.fault_of_data(e):
                        raise
                    tool.complain(d, f"{at}the base's chat template cannot lay it out to be learnt: {e}")
                n = len(prompt) + len(learnt)
                if n <= o.max_seq_len:
                    out.append((prompt, learnt))
                elif o.trial is not None:
                    over.append({"item": d, "line": int(where.split()[1].rstrip(":")) if where else None,
                                 "message": i, "tokens": n})
                else:
                    tool.complain(d, f"{at}{n} tokens, limit {o.max_seq_len}: its prompt and the answer, laid out by "
                                     f"the base's chat template, are longer than max_seq_len; they are not cut, which "
                                     f"would teach a reply that stops halfway")
    return count, out, over


def run_doc(o, base, examples_, sequences):
    """What a checkpoint's `run.json` says it was made by; `sequences` is how many there are."""
    doc = {k: getattr(o, k) for k in COMPARED}
    doc["base"] = base
    doc["examples"] = list(examples_)
    doc["sequences"] = sequences
    return doc


def differs(mine, theirs):
    """The first field of `run.json` that differs, in the order options, base, examples; None when
    equal. One that gives another number of sequences, or none, as a checkpoint made when a chat
    was one sequence does, has steps that are not this run's: its `examples` differ (FS-25)."""
    for k in (*COMPARED, "base", "examples"):
        if mine.get(k) != theirs.get(k):
            return k
    return None if mine["sequences"] == theirs.get("sequences") else "examples"


def schedule(n, total, seed):
    """Which sequence each step trains on, 1 to `total`: each epoch a permutation drawn from `seed`
    and the epoch, so a call resumed at any step trains on what the first would have."""
    order = []
    epoch = 0
    while len(order) < total:
        perm = list(range(n))
        random.Random(f"{seed}:{epoch}").shuffle(perm)
        order += perm
        epoch += 1
    return order[:total]


def train(args, model, examples, call, watching=None):
    """One call of the tool: what needs no PyTorch, the training in a child process of its own, then
    the GGUF and the result's `structuredContent` (FS-16). A failure is raised as `tool.Failed`, a
    complaint as `tool.Complained`, a cancelled run as `tool.Cancelled`."""
    o = Options.of(args)
    base_digest, example_digests = inputs(model, examples)
    dev = device(o, call)
    bad = option_problem(o) or (gguf.type_problem(o.gguf_type) if o.gguf_type else None)
    if bad:
        tool.fail("capability", bad)
    watching = watching or tool.Watch()
    with call.working(watching) as work:
        return _run(o, dev, call, base_digest, example_digests, work, watching)


def _run(o, dev, call, base_digest, example_digests, work, watching):
    try:
        hf, base_doc, _ = files.read_artifact(call.path(base_digest), work / "base", look=watching.look)
    except ValueError as e:
        tool.complain(base_digest, f"the model's weights: {e}")
    why = files.model_problem(hf)
    if why:
        tool.complain(base_digest, f"the model's weights: it is not a weights artifact that can be trained: {why}")
    if not o.gguf_type:
        # The base's own (FS-16), which its academia.json says.
        theirs = base_doc.get("ggufType") or gguf.DEFAULT
        bad = gguf.type_problem(theirs)
        if bad:
            tool.complain(base_digest, f"the model's weights: its academia.json gives the {bad}")
        o.gguf_type = theirs
    o.gguf_type = o.gguf_type.lower()
    o.device = dev
    # A trial run reads and writes no checkpoint, whatever place there is for one (FS-36).
    if o.trial is not None:
        call = tool.Call(**dict(call.doc(), checkpoint=None))
    job = {"options": asdict(o), "base": base_digest, "examples": list(example_digests), "hf": str(hf),
           "work": str(work), "call": call.doc()}
    (work / "job.json").write_text(json.dumps(job), encoding="utf-8")
    kills = cgroup.oom_kills()
    code = watch(o, work, [sys.executable, "-m", "academia.train", str(work / "job.json")], watching)
    tool.ended(work, code, tool.TRAINING, kills)
    result = json.loads((work / RESULT).read_text(encoding="utf-8"))
    out_hf = work / "merged" / "hf"
    model_gguf = work / "merged" / files.GGUF
    began = time.monotonic()
    layers = converted("trained", out_hf, model_gguf, o, watching, test_extra_layer=o.test_gguf_extra_layer)
    if o.trial is not None:
        return trial_report(o, dev, base_digest, result, result["mergeSeconds"] + time.monotonic() - began, work, call,
                            watching)
    # The examples read across every item, of which one of JSON Lines holds many, and their
    # sequences, which steps and epochs count (FS-18).
    total, n = result["steps"], result["sequenceCount"]
    doc = files.manifest(
        "train", base=base_digest, examples=list(example_digests),
        exampleCount=result["exampleCount"], sequenceCount=n,
        lora={"rank": o.rank, "alpha": o.alpha, "targets": o.targets},
        lr=o.lr, epochs=o.epochs if o.steps is None else round(total / n, 4), seed=o.seed, steps=total,
        resumedFrom=result["resumedFrom"], checkpointDiscarded=result["checkpointDiscarded"],
        loss={"first": result["first"], "last": result["last"]}, device=dev, precision=result["precision"],
        ggufType=o.gguf_type, ggufLayers=layers, cacheFreed=result["cacheFreed"])
    artifact = work / "weights.tar"
    files.write_artifact(artifact, out_hf, model_gguf, doc, watching.look)
    shutil.rmtree(work / "merged", ignore_errors=True)
    named = call.emit(artifact, watching)
    return call.finish({"weights": named, "academia": doc}, watching)


def converted(what, hf, out, o, watching, **options):
    """The `what` model at `hf` as the GGUF `out`: how many layers it holds. A converter or quantizer
    that ends with an error ends the call: `budget` where it was killed at the memory limit,
    `transient` where it was killed otherwise, and else `capability`, as does the GGUF it wrote
    wrong, since the same model would end it so again (FS-39, FS-68)."""
    failed = f"the {what} model could not be converted to GGUF: "
    try:
        _, layers = gguf.convert(hf, out, o.gguf_type, test_end=o.test_end, **options,
                                 run=lambda command, env=None: tool.run(command, watching, capture=True, env=env))
        return layers
    except gguf.Ended as e:
        tool.check_memory(e.what, e.code, e.kills)
        tool.fail("transient" if e.code == tool.KILLED else "capability", failed + str(e))
    except RuntimeError as e:
        tool.fail("capability", failed + str(e))


def trial_report(o, dev, base_digest, result, save_seconds, work, call, watching):
    """`trial.json`, answered in place of weights; the merged model and its GGUF are discarded (FS-36)."""
    shutil.rmtree(work / "merged", ignore_errors=True)
    seconds = [s["seconds"] for s in result["trialSteps"]]
    limit = cgroup.limit()
    doc = {"made": "trial", "academia": __version__, "base": base_digest, "device": dev,
           "precision": result["precision"], "maxSeqLen": o.max_seq_len,
           "examples": {"count": result["exampleCount"], "longestTokens": result["longestTokens"]},
           "steps": result["trialSteps"],
           "stepSeconds": {"longest": max(seconds) if seconds else None,
                           "mean": round(sum(seconds) / len(seconds), 3) if seconds else None},
           "saveSeconds": round(save_seconds, 3),
           "memory": None if limit is None else {"limitMiB": cgroup.mib(limit), "peakMiB": cgroup.mib(cgroup.peak())},
           "overLimit": result["overLimit"]}
    report = work / "trial.json"
    report.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return call.finish({"report": call.emit(report, watching)}, watching)


def watch(o, work, command, watching=None):
    """The child run in a session of its own, watched once a second: the steps it trained are handed
    to `watching` as the task's status (FS-24); a step begun more than step_timeout seconds ago
    ends the call, the child and its descendants killed first (FS-34); and a cancelled task kills
    them too. The child's exit status otherwise."""
    watching = watching or tool.Watch()
    steps = tool.Steps(work)

    def tick():
        for s in steps.new():
            watching.status(s)
        if o.step_timeout > 0:
            s = read_step(work)
            if s and s.get("step") is not None and time.monotonic() - s["began"] > o.step_timeout:
                tool.fail("capability", timed_out(s, o.step_timeout))

    try:
        return tool.run(command, watching, tick)
    finally:
        for s in steps.new():
            watching.status(s)


def timed_out(s, timeout):
    kept = (f"the checkpoint of step {s['kept']} is kept" if s.get("kept") is not None
            else "no checkpoint was written")
    return (f"step {s['step']} of {s['total']}, a sequence of {s['tokens']} tokens, did not finish in {timeout} s; "
            f"{kept}")


class _Unwatched:
    """The options of a run whose steps have no limit: what `watch` reads of them."""
    step_timeout = 0


Unwatched = _Unwatched()


def read_step(work):
    try:
        return json.loads((work / STEP).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_step(work, step, total, tokens, kept):
    """The step the child has begun, with its sequence's tokens and the time, or None between steps.
    The time is the monotonic clock's, which is the host's and so its parent's too: no change of
    the wall clock ends a step."""
    tmp = work / f".{STEP}"
    tmp.write_text(json.dumps({"step": step, "total": total, "tokens": tokens, "kept": kept,
                               "began": time.monotonic()}), encoding="utf-8")
    os.replace(tmp, work / STEP)


def held_for_test(o):
    """test_held_mib, "<n>:<mib>", as (n, mib); None when not given."""
    if not o.test_held_mib:
        return None
    n, _, mib = o.test_held_mib.partition(":")
    try:
        return int(n), int(mib)
    except ValueError:
        tool.fail("capability", f"test_held_mib {o.test_held_mib}: give <step>:<MiB>")


def guard(o, step, longest):
    """Ends the call `budget` when what the container holds, `anon` + `shmem`, is 90% of its memory
    limit or more before `step` (FS-35). A container with no limit is not read."""
    limit = cgroup.limit()
    if limit is None:
        return
    test = held_for_test(o)
    held = test[1] * cgroup.MIB if test and test[0] == step else cgroup.held()
    if held is None or held < GUARD * limit:
        return
    trained = (f"the longest sequence trained had {longest} tokens" if longest
               else "this run has trained no sequence")
    tool.fail("budget", f"memory: {cgroup.mib(held)} MiB of {cgroup.mib(limit)} MiB held before step {step}; {trained}")


RESULT = "result.json"


def child(path):
    """The child: the examples checked, the steps, the adapter merged and saved under `work`/merged/hf,
    and what it did in `work`/result.json. Having ended the call, it marks why in `work`/ended.json."""
    job = json.loads(Path(path).read_text(encoding="utf-8"))
    work = Path(job["work"])
    try:
        result = _learn(Options(**job["options"]), job, work, tool.Call(**job["call"]))
    except (tool.Failed, tool.Complained) as e:
        tool.mark(work, e)
        return 1
    (work / RESULT).write_text(json.dumps(result), encoding="utf-8")
    return 0


def _learn(o, job, work, call):
    hf, dev = Path(job["hf"]), o.device
    base_digest, example_digests = job["base"], job["examples"]
    unloadable = "the model's weights: it is not a weights artifact that can be trained: "
    try:
        tokenizer = files.tokenizer_of(hf)
        files.check_template(tokenizer)
    except ValueError as e:
        tool.complain(base_digest, unloadable + str(e))
    if o.trial is not None and o.trial < 1:
        tool.fail("capability", f"trial {o.trial}: a trial run trains at least 1 step")
    if o.step_timeout < 0:
        tool.fail("capability", f"step_timeout {o.step_timeout}: give seconds, or 0 for none")
    held_for_test(o)
    count, sequences, over = checked_examples(call, example_digests, tokenizer, o)
    lengths = [len(prompt) + len(learnt) for prompt, learnt in sequences]
    if o.trial is not None:
        # The longest sequences by tokens, longest first, one step each (FS-36).
        trial_order = sorted(range(len(sequences)), key=lambda i: -lengths[i])[:o.trial]
        total = len(trial_order)
    else:
        total = o.steps if o.steps is not None else o.epochs * len(sequences)
        if total < 1:
            tool.fail("capability", f"{total} steps to train: give steps or epochs of at least 1")

    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM

    unseen(torch, dev, call)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    torch.manual_seed(o.seed)
    random.seed(o.seed)
    np.random.seed(o.seed % (2 ** 32))
    # bfloat16 where the device has it natively, float32 elsewhere.
    precision = backend.precision(dev, torch)
    try:
        # Tensors of other shapes than config.json gives are told, and complained of below: left to
        # Transformers they are a RuntimeError, which PyTorch raises where memory runs out too.
        model, info = AutoModelForCausalLM.from_pretrained(
            str(hf), dtype=backend.dtype(torch, precision), local_files_only=True, ignore_mismatched_sizes=True,
            output_loading_info=True)
    except Exception as e:  # noqa: BLE001 - what is no fault of the files is raised again
        # A RuntimeError may be PyTorch's, out of memory: never called the files' fault.
        if isinstance(e, RuntimeError) or not files.fault_of_data(e):
            raise
        tool.complain(base_digest, f"{unloadable}its model cannot be loaded: {type(e).__name__}: {e}")
    why = files.mismatched(info)
    if why:
        tool.complain(base_digest, f"{unloadable}its model cannot be loaded: {why}")
    if not matches(o.targets, [name for name, _ in model.named_modules()]):
        tool.fail("capability", f"targets {','.join(o.targets)}: the model has no module of any of these names")
    config = LoraConfig(r=o.rank, lora_alpha=o.alpha, target_modules=o.targets, lora_dropout=0.0, bias="none",
                        task_type="CAUSAL_LM")
    try:
        model = get_peft_model(model, config)
    except ValueError as e:
        tool.fail("capability", f"targets {','.join(o.targets)}: LoRA cannot adapt them: {e}")
    model.to(dev)
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=o.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)
    order = trial_order if o.trial is not None else schedule(len(sequences), total, o.seed)
    mine = run_doc(o, base_digest, example_digests, len(sequences))
    declared = call.checkpoint is not None

    # The checkpoint an earlier call left, resumed only if it was made by this same run (FS-25).
    # One made by another is not read further, and not removed: it stays until this run writes its
    # first in its place, or ends well, for a call of its own to resume from if it does neither.
    start, resumed, discarded, first_loss, found = 0, None, None, None, False
    if declared:
        ck = work / "checkpoint.tar"
        if call.read_checkpoint(ck):
            found = True
            theirs, state = read_checkpoint(ck, work / "checkpoint")
            discarded = differs(mine, theirs)
            if discarded is None:
                saved = torch.load(state, map_location="cpu", weights_only=False)
                set_peft_model_state_dict(model, saved["adapter"])
                optimizer.load_state_dict(saved["optimizer"])
                scheduler.load_state_dict(saved["scheduler"])
                torch.set_rng_state(saved["rng"]["torch"])
                random.setstate(saved["rng"]["python"])
                np.random.set_state(saved["rng"]["numpy"])
                start = resumed = saved["step"]
                first_loss = saved.get("first_loss")
                print(f"academia train: resumed from step {start}", flush=True)
            else:
                print(f"academia train: the checkpoint was made with another {discarded}: training from step 0", flush=True)
    # The test's exit is only for a run that began with no checkpoint.
    began_fresh = not found

    # The checkpoint the call's state holds of this run, named when a step does not finish (FS-34).
    kept, longest, freed, trial_steps = resumed, 0, 0, []
    last_loss = None
    ending.here(o.test_end, "training")
    for step in range(start + 1, total + 1):
        i = order[step - 1]
        guard(o, step, longest)
        write_step(work, step, total, lengths[i], kept)
        if o.test_stall_at_step == step:
            print(f"academia train: test_stall_at_step {step}: the step computes nothing, as the test asks", flush=True)
            while True:
                time.sleep(3600)
        began = time.monotonic()
        # The loss counts every token after the prompt, and none of it (FS-67).
        prompt, learnt = sequences[i]
        x = torch.tensor([[*prompt, *learnt]], device=dev)
        y = torch.tensor([[*[-100] * len(prompt), *learnt]], device=dev)
        loss = model(input_ids=x, labels=y).loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        last_loss = float(loss.detach().float().cpu())
        # The step's tensors dropped, and the backend's cache returned to the device (FS-33).
        del x, y, loss
        freed += backend.free(torch, dev)
        write_step(work, None, total, None, kept)
        longest = max(longest, lengths[i])
        if o.trial is not None:
            trial_steps.append({"step": step, "tokens": lengths[i], "learnt": len(learnt),
                                "seconds": round(time.monotonic() - began, 3)})
        if first_loss is None:
            first_loss = last_loss
        print(f"academia train: step {step}/{total} loss {last_loss:.4f}", flush=True)
        if declared and o.checkpoint_every > 0 and step % o.checkpoint_every == 0 and step < total:
            state = {"adapter": get_peft_model_state_dict(model), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "step": step, "first_loss": first_loss,
                     "rng": {"torch": torch.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state()}}
            write_checkpoint(work, mine, state, torch, call)
            kept = step
        # The step, for the task's status: marked where a checkpoint is due, written or not (FS-24).
        tool.note_step(work, step, total, last_loss, o.checkpoint_every > 0 and step % o.checkpoint_every == 0 and step < total)
        if o.test_exit_after_step is not None and began_fresh and step == o.test_exit_after_step:
            tool.fail("transient", f"test_exit_after_step {step}: the run ends after its step {step}, as the test asks")

    # The adapter merged into the base and saved as safetensors (FS-16); the parent converts it.
    merging = time.monotonic()
    merged = model.merge_and_unload()
    out_hf = work / "merged" / "hf"
    out_hf.mkdir(parents=True)
    merged.to("cpu").save_pretrained(str(out_hf), safe_serialization=True)
    for p in files.hf_files(hf):
        if p.suffix != ".safetensors" and p.name not in ("config.json", "generation_config.json", "model.safetensors.index.json"):
            shutil.copyfile(p, out_hf / p.name)
    for leftover in ("adapter_config.json", "adapter_model.safetensors"):
        (out_hf / leftover).unlink(missing_ok=True)
    return {"steps": total, "resumedFrom": resumed, "checkpointDiscarded": discarded, "first": first_loss, "last": last_loss,
            "exampleCount": count, "sequenceCount": len(sequences), "precision": precision, "cacheFreed": freed,
            "mergeSeconds": time.monotonic() - merging, "trialSteps": trial_steps, "overLimit": over,
            "longestTokens": max(lengths + [e["tokens"] for e in over], default=0)}


def write_checkpoint(work, run, state, torch, call):
    """The checkpoint, a tar of `run.json` and the training state, written as the call's state."""
    d = work / "checkpoint-out"
    d.mkdir(exist_ok=True)
    (d / RUN).write_text(json.dumps(run, sort_keys=True), encoding="utf-8")
    torch.save(state, d / STATE)
    tar = work / "checkpoint-out.tar"
    with tarfile.open(tar, "w") as t:
        t.add(str(d / RUN), arcname=RUN)
        t.add(str(d / STATE), arcname=STATE)
    call.write_checkpoint(tar)
    tar.unlink()
    shutil.rmtree(d, ignore_errors=True)


def read_checkpoint(path, dest):
    """(run.json, the state's path) of a checkpoint; a checkpoint that cannot be read is one of another
    run, its `run.json` empty."""
    dest.mkdir(exist_ok=True)
    try:
        with tarfile.open(path) as t:
            for name in (RUN, STATE):
                with t.extractfile(name) as src, open(dest / name, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
        return json.loads((dest / RUN).read_text(encoding="utf-8")), dest / STATE
    except (tarfile.TarError, OSError, ValueError, KeyError, TypeError):
        return {}, dest / STATE


if __name__ == "__main__":
    sys.exit(child(sys.argv[1]))
