"""The tool `pretrain` of `academia serve` (FS-26 to FS-33): a byte-level BPE tokenizer and a decoder in
Llama's shape, both learnt from text alone, answered as a weights artifact as the tool `train`
answers one.

The run, in order: the device, chosen as `train` chooses it (FS-22, FS-23); the options, which must
be a model's shape, and `text`, a list of artifacts, none of them weights (FS-29); every item read
and checked before the tokenizer is learnt (FS-30); then, in a child process that ends before
llama.cpp's converter starts, as `train`'s does: the checkpoint, resumed only if made by the same
options and items, its tokenizer with it (FS-31); else the tokenizer learnt from the items; the
steps; the model saved. Last, the GGUF and the result."""
import argparse
import codecs
import json
import math
import os
import random
import shutil
import sys
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path

from academia import backend, cgroup, ending, files, gguf, tool
from academia import train as fine

SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
END_OF_TEXT, END_OF_TURN = SPECIAL[0], SPECIAL[2]
# A ChatML template: `train` takes as its base only a model that has one (FS-15, FS-28).
CHAT_TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
                 "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
# The options a checkpoint must have been made with to be resumed, in the order they are compared,
# before the items (FS-31). No test_ argument is compared.
COMPARED = ("layers", "hidden", "heads", "kv_heads", "intermediate", "vocab", "separator", "seq_len", "batch", "lr",
            "warmup", "steps", "tokens", "seed", "checkpoint_every", "gguf_type", "device")
RUN, STATE, TOKENIZER = "run.json", "state.pt", "tokenizer.json"
RESULT = "result.json"
CHUNK = 1 << 20


@dataclass
class Options:
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    intermediate: int
    vocab: int
    separator: str | None
    seq_len: int
    batch: int
    lr: float
    warmup: int
    steps: int | None
    tokens: int | None
    seed: int
    checkpoint_every: int
    gguf_type: str
    device: str | None
    test_exit_after_step: int | None
    test_end: str | None = None

    @staticmethod
    def of(args):
        return Options(
            layers=args.layers, hidden=args.hidden, heads=args.heads,
            kv_heads=args.kv_heads if args.kv_heads is not None else args.heads,
            intermediate=args.intermediate if args.intermediate is not None else 4 * args.hidden,
            vocab=args.vocab, separator=args.separator, seq_len=args.seq_len, batch=args.batch, lr=args.lr, warmup=args.warmup,
            steps=args.steps, tokens=args.tokens, seed=args.seed, checkpoint_every=args.checkpoint_every,
            gguf_type=args.gguf_type.lower(), device=args.device, test_exit_after_step=args.test_exit_after_step,
            test_end=args.test_end)

    def total_steps(self):
        """The steps to train: --steps, or --tokens over batch x sequence length, rounded up."""
        if self.steps is not None:
            return self.steps
        return math.ceil(self.tokens / (self.batch * self.seq_len))


def add_arguments(p):
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--kv-heads", type=int, default=None, help="default the heads")
    p.add_argument("--intermediate", type=int, default=None, help="default 4 x hidden")
    p.add_argument("--vocab", type=int, default=8192, help="the most tokens the tokenizer learns")
    p.add_argument("--separator", default=None, metavar="LINE",
                   help="split each item into documents at every line equal to this one")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=100, help="steps over which the learning rate rises")
    length = p.add_mutually_exclusive_group(required=True)
    length.add_argument("--steps", type=int, default=None)
    length.add_argument("--tokens", type=int, default=None, help="tokens to train on, in place of --steps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint-every", type=int, default=500)
    p.add_argument("--gguf-type", default=gguf.DEFAULT)
    p.add_argument("--device", default=None,
                   help="cpu, to train on the CPU where the server was given no GPU; at an endpoint, the "
                        "server's own device or nothing")
    p.add_argument("--test-exit-after-step", type=int, default=None, help=argparse.SUPPRESS)
    tool.add_test_arguments(p)
    ending.add_argument(p, *fine.PARTS)


def joined(argv):
    """`argv` with `--separator <line>` given as one word, `--separator=<line>`: argparse takes a
    line that begins with `-`, such as `---`, for an option of its own otherwise (FS-32)."""
    out, it = [], iter(argv)
    for a in it:
        if a == "--separator":
            nxt = next(it, None)
            out.append(a if nxt is None else f"{a}={nxt}")
        else:
            out.append(a)
    return out


def shape_problem(o):
    """What makes the options no model's shape, or None."""
    for name in ("layers", "hidden", "heads", "kv_heads", "intermediate", "seq_len", "batch"):
        if getattr(o, name) < 1:
            return f"{name} is {getattr(o, name)}: it must be at least 1"
    if o.hidden % o.heads:
        return f"hidden {o.hidden} is not a multiple of heads {o.heads}"
    if o.hidden // o.heads % 2:
        # A head's positions are rotated in pairs of its values.
        return f"hidden {o.hidden} over heads {o.heads} is {o.hidden // o.heads}, the size of a head: it must be even"
    if o.heads % o.kv_heads:
        return f"heads {o.heads} is not a multiple of kv_heads {o.kv_heads}"
    if o.vocab < len(SPECIAL) + 256:
        return f"vocab {o.vocab} is below {len(SPECIAL) + 256}: the special tokens and the 256 bytes"
    if o.separator is not None and ("\n" in o.separator or "\r" in o.separator):
        return "separator is one line: it holds no line ending"
    if o.total_steps() < 1:
        return "no step to train: give steps or tokens of at least 1"
    if o.warmup < 0 or o.lr <= 0:
        return "warmup must be at least 0, and lr above 0"
    return gguf.type_problem(o.gguf_type)


def given(text):
    """The digests of the items given, each once, in digest order however they are listed (FS-3); the
    call ends where there is none (FS-29). The server has checked that `text` is a list of
    artifacts."""
    digests = sorted(set(tool.artifacts_of(text) or []))
    if not digests:
        tool.fail("capability", "pretrain was given no text: give text items as text")
    return digests


def inputs(text, call):
    """The digests of the items to learn from, none of them weights (FS-29)."""
    digests = given(text)
    for d in digests:
        if is_weights(call.path(d)):
            tool.fail("capability", f"pretrain reads no model's weights, and the artifact {tool.named(d)} is one: "
                                    f"a model learnt from text alone has no base")
    return digests


def is_weights(path):
    """Whether the file is a weights artifact: a tar with a member under `hf/` (files.py), wherever
    it comes among them. One cut short after such a member is one too."""
    try:
        with tarfile.open(path) as t:
            return any(files.member_name(m).startswith("hf/") for m in t)
    except files.BAD_TAR:
        return False
    except OSError as e:
        if e.errno is not None:     # the disk's, and no decompressor's
            raise
        return False


def text_problem(path):
    """Why the item at `path` is not a text item, or None: it is empty, or not UTF-8, naming the
    first byte that does not decode, counted from 0 (FS-30, FS-48). Read as it streams, never
    whole."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    # `begins` is where what the decoder is given next begins in the file: the bytes it still
    # holds, of a character it has not the end of, and the chunk.
    size = begins = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(CHUNK)
            try:
                decoder.decode(chunk, final=not chunk)
            except UnicodeDecodeError as e:
                return f"not UTF-8: the byte at {begins + e.start} does not decode"
            size += len(chunk)
            begins = size - len(decoder.getstate()[0])
            if not chunk:
                break
    return None if size else "empty: a text item holds some text"


def pretrain(args, text, call, watching=None):
    """One call of the tool: the result's `structuredContent` (FS-16). A failure is raised as
    `tool.Failed`, a complaint as `tool.Complained`, a cancelled run as `tool.Cancelled`."""
    o = Options.of(args)
    given(text)     # whatever the device and the shape
    dev = fine.device(o, call)
    bad = shape_problem(o)
    if bad:
        tool.fail("capability", bad)
    digests = inputs(text, call)
    watching = watching or tool.Watch()
    with call.working(watching) as work:
        return _run(o, dev, call, digests, work, watching)


def _run(o, dev, call, digests, work, watching):
    # Every item read and checked before the tokenizer is learnt (FS-30).
    for d in digests:
        why = text_problem(call.path(d))
        if why:
            tool.complain(d, why)
    o.device = dev
    # The items are read where the call's artifacts are, each a file named by its digest.
    job = {"options": asdict(o), "items": digests, "dir": call.artifacts, "work": str(work), "call": call.doc()}
    (work / "job.json").write_text(json.dumps(job), encoding="utf-8")
    # Watched as `train`'s child is, with no limit on a step: its steps are the run's status.
    kills = cgroup.oom_kills()
    code = fine.watch(fine.Unwatched, work, [sys.executable, "-m", "academia.pretrain", str(work / "job.json")], watching)
    tool.ended(work, code, tool.TRAINING, kills)
    result = json.loads((work / RESULT).read_text(encoding="utf-8"))
    out_hf = work / "model" / "hf"
    model_gguf = work / "model" / files.GGUF
    layers = fine.converted("pretrained", out_hf, model_gguf, o, watching)
    steps = result["steps"]
    doc = files.manifest(
        "pretrain", base=None, items=digests,
        shape={"layers": o.layers, "hidden": o.hidden, "heads": o.heads, "kvHeads": o.kv_heads,
               "intermediate": o.intermediate, "vocab": result["vocab"], "seqLen": o.seq_len, "tiedEmbeddings": True},
        vocabAsked=o.vocab, separator=o.separator, documents=result["documents"], endOfText=result["endOfText"],
        parameters=result["parameters"], lr=o.lr, warmup=o.warmup, batch=o.batch, seed=o.seed, steps=steps,
        tokens=steps * o.batch * o.seq_len, resumedFrom=result["resumedFrom"],
        checkpointDiscarded=result["checkpointDiscarded"], tokenizerFrom=result["tokenizerFrom"],
        loss={"first": result["first"], "last": result["last"]}, device=dev, precision=result["precision"],
        ggufType=o.gguf_type, ggufLayers=layers, cacheFreed=result["cacheFreed"])
    artifact = work / "weights.tar"
    files.write_artifact(artifact, out_hf, model_gguf, doc, watching.look)
    shutil.rmtree(work / "model", ignore_errors=True)
    named = call.emit(artifact, watching)
    return call.finish({"weights": named, "academia": doc}, watching)


# --- the child: the tokenizer, the steps and the model


def child(path):
    """The child: the tokenizer, the steps, and the model saved under `work`/model/hf, with what it
    did in `work`/result.json. Having ended the call, it marks why in `work`/ended.json."""
    job = json.loads(Path(path).read_text(encoding="utf-8"))
    work = Path(job["work"])
    try:
        result = _learn(Options(**job["options"]), job, work, tool.Call(**job["call"]))
    except (tool.Failed, tool.Complained) as e:
        tool.mark(work, e)
        return 1
    (work / RESULT).write_text(json.dumps(result), encoding="utf-8")
    return 0


def run_doc(o, items):
    doc = {k: getattr(o, k) for k in COMPARED}
    doc["items"] = list(items)
    return doc


def differs(mine, theirs):
    """The first field of `run.json` that differs, options first in their order, then the items;
    None when equal."""
    for k in (*COMPARED, "items"):
        if mine.get(k) != theirs.get(k):
            return k
    return None


def split(lines, separator):
    """The documents of one item's `lines`: with `separator`, cut at every line equal to it once its
    line ending is removed, the line dropped, and a document of nothing but white space skipped;
    without it, the item whole, as one document (FS-32). One document is held at a time."""
    if separator is None:
        yield "".join(lines)
        return
    doc = []
    for line in lines:
        if line.rstrip("\r\n") == separator:
            text = "".join(doc)
            doc = []
            if text.strip():
                yield text
        else:
            doc.append(line)
    text = "".join(doc)
    if text.strip():
        yield text


def documents(d, items, separator):
    """Every item's documents, items in digest order, each read line by line (FS-32)."""
    for digest in items:
        with open(d / digest, encoding="utf-8", newline="") as f:
            yield from split(f, separator)


def learn_tokenizer(o, d, items):
    """A BPE tokenizer of at most vocab tokens with GPT-2's byte-level pre-tokenizer and decoder,
    learnt from the documents in turn, items in digest order, the special tokens first. BPE stops
    short of vocab on a narrow corpus, and the model is shaped to what it reached (FS-26)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(vocab_size=o.vocab, special_tokens=list(SPECIAL),
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(documents(d, items, o.separator), trainer=trainer)
    return tok


def write_tokenizer(tok, o, out):
    """tokenizer.json and tokenizer_config.json, with the chat template, under `out`."""
    tok.save(str(out / TOKENIZER))
    added = {str(tok.token_to_id(t)): {"content": t, "lstrip": False, "normalized": False, "rstrip": False,
                                       "single_word": False, "special": True} for t in SPECIAL}
    config = {"tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": o.seq_len, "bos_token": None,
              "eos_token": END_OF_TURN, "pad_token": END_OF_TEXT, "unk_token": None,
              "clean_up_tokenization_spaces": False, "added_tokens_decoder": added, "chat_template": CHAT_TEMPLATE}
    (out / "tokenizer_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def windows(tok, d, items, o):
    """The documents tokenized, each followed by <|endoftext|>, joined in the items' digest order and
    cut into windows of seq_len tokens: (an int32 array of shape (windows, seq_len), the documents,
    the <|endoftext|> tokens in the stream). The stream is built as token ids, document by document,
    so memory follows the tokens and the largest document, not an item's text (FS-32)."""
    import numpy as np
    end = tok.token_to_id(END_OF_TEXT)
    parts, docs = [], 0
    for text in documents(d, items, o.separator):
        ids = tok.encode(text, add_special_tokens=False).ids
        del text
        part = np.empty(len(ids) + 1, dtype=np.int32)
        part[:-1] = ids
        part[-1] = end
        del ids
        parts.append(part)
        docs += 1
    if not parts:
        tool.fail("capability", "the items hold no document: every one is white space between separator lines")
    stream = np.concatenate(parts)
    del parts
    ends = int(np.count_nonzero(stream == end))
    n = len(stream) // o.seq_len
    if n < 1:
        tool.fail("capability", f"the text is {len(stream)} tokens, fewer than one window of seq_len {o.seq_len}")
    return stream[:n * o.seq_len].reshape(n, o.seq_len), docs, ends


class Order:
    """Which windows each step trains on: each pass over the windows a permutation drawn from the
    seed and the pass, so a call resumed at any step trains on what the first would have."""

    def __init__(self, n, seed):
        self.n, self.seed, self.perms = n, seed, {}

    def window(self, i):
        p, k = divmod(i, self.n)
        if p not in self.perms:
            perm = list(range(self.n))
            random.Random(f"{self.seed}:{p}").shuffle(perm)
            self.perms = {p: perm}
        return self.perms[p][k]

    def batch(self, step, size):
        return [self.window((step - 1) * size + j) for j in range(size)]


def rate(o, total):
    """The learning rate's factor after `k` scheduler steps: rising linearly over warmup steps,
    then falling on a cosine to a tenth."""
    def factor(k):
        step = k + 1
        if o.warmup and step <= o.warmup:
            return step / o.warmup
        span = max(1, total - o.warmup)
        progress = min(1.0, (step - o.warmup) / span)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
    return factor


def parameters_of(hf):
    """The parameters the saved model holds: each tensor of its *.safetensors counted once, as
    stored, so a tied tensor counts once (FS-26)."""
    total = 0
    for p in sorted(Path(hf).glob("*.safetensors")):
        with open(p, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
        for name, t in header.items():
            if name != "__metadata__":
                total += math.prod(t.get("shape") or [])
    return total


def _learn(o, job, work, call):
    d, items, dev = Path(job["dir"]), job["items"], o.device
    total = o.total_steps()

    import numpy as np
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    fine.unseen(torch, dev, call)
    torch.set_num_threads(max(1, min(8, len(os.sched_getaffinity(0)))))
    mine = run_doc(o, items)
    declared = call.checkpoint is not None

    # The checkpoint an earlier call left, resumed only if made by this same run (FS-31).
    saved, discarded, found = None, None, False
    if declared:
        ck = work / "checkpoint.tar"
        if call.read_checkpoint(ck):
            found = True
            theirs, state, tok_file = read_checkpoint(ck, work / "checkpoint")
            discarded = differs(mine, theirs)
            if discarded is None:
                saved = (state, tok_file)
            else:
                print(f"academia pretrain: the checkpoint was made with another {discarded}: training from step 0 "
                      f"with a tokenizer learnt again", flush=True)
            ck.unlink(missing_ok=True)

    from tokenizers import Tokenizer
    if saved:
        tok, tokenizer_from = Tokenizer.from_file(str(saved[1])), "checkpoint"
    else:
        tok, tokenizer_from = learn_tokenizer(o, d, items), "items"
    print(f"academia pretrain: a tokenizer of {tok.get_vocab_size()} tokens, from the {tokenizer_from}", flush=True)
    data, docs, ends = windows(tok, d, items, o)
    vocab = tok.get_vocab_size()
    order = Order(len(data), o.seed)

    torch.manual_seed(o.seed)
    random.seed(o.seed)
    np.random.seed(o.seed % (2 ** 32))
    config = LlamaConfig(
        vocab_size=vocab, hidden_size=o.hidden, intermediate_size=o.intermediate, num_hidden_layers=o.layers,
        num_attention_heads=o.heads, num_key_value_heads=o.kv_heads, head_dim=o.hidden // o.heads,
        hidden_act="silu", max_position_embeddings=o.seq_len, rms_norm_eps=1e-5,
        attention_bias=False, mlp_bias=False, tie_word_embeddings=True,
        bos_token_id=tok.token_to_id(END_OF_TEXT), eos_token_id=tok.token_to_id(END_OF_TURN),
        pad_token_id=tok.token_to_id(END_OF_TEXT))
    model = LlamaForCausalLM(config)
    model.to(dev)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=o.lr, betas=(0.9, 0.95), weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate(o, total))
    start, resumed, first_loss = 0, None, None
    if saved:
        state = torch.load(saved[0], map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"]["torch"])
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        start = resumed = state["step"]
        first_loss = state.get("first_loss")
        del state
        print(f"academia pretrain: resumed from step {start}", flush=True)
    # The test's exit is only for a run that began with no checkpoint.
    began_fresh = not found
    # bfloat16 by autocast where the device has it natively, float32 elsewhere, never float16.
    precision = backend.precision(dev, torch)
    kind = "cpu" if dev == "cpu" else backend.BACKEND
    autocast = (lambda: torch.autocast(device_type=kind, dtype=torch.bfloat16)) if precision == backend.BFLOAT16 else None

    last_loss, freed = None, 0
    ending.here(o.test_end, "training")
    for step in range(start + 1, total + 1):
        x = torch.from_numpy(data[order.batch(step, o.batch)]).to(dev, dtype=torch.long)
        if autocast:
            with autocast():
                loss = model(input_ids=x, labels=x).loss
        else:
            loss = model(input_ids=x, labels=x).loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        last_loss = float(loss.detach().float().cpu())
        del x, loss
        freed += backend.free(torch, dev)
        if first_loss is None:
            first_loss = last_loss
        print(f"academia pretrain: step {step}/{total} loss {last_loss:.4f}", flush=True)
        if declared and o.checkpoint_every > 0 and step % o.checkpoint_every == 0 and step < total:
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "step": step, "first_loss": first_loss,
                     "rng": {"torch": torch.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state()}}
            write_checkpoint(work, mine, state, tok, torch, call)
            del state
        # The step, for the task's status: marked where a checkpoint is due, written or not (FS-24).
        tool.note_step(work, step, total, last_loss, o.checkpoint_every > 0 and step % o.checkpoint_every == 0 and step < total)
        if o.test_exit_after_step is not None and began_fresh and step == o.test_exit_after_step:
            tool.fail("transient", f"test_exit_after_step {step}: the run ends after its step {step}, as the test asks")

    out_hf = work / "model" / "hf"
    out_hf.mkdir(parents=True)
    model.to("cpu").save_pretrained(str(out_hf), safe_serialization=True)
    write_tokenizer(tok, o, out_hf)
    return {"steps": total, "resumedFrom": resumed, "checkpointDiscarded": discarded, "tokenizerFrom": tokenizer_from,
            "first": first_loss, "last": last_loss, "parameters": parameters_of(out_hf), "vocab": vocab,
            "documents": docs, "endOfText": ends, "precision": precision, "cacheFreed": freed}


def write_checkpoint(work, run, state, tok, torch, call):
    """The checkpoint, a tar of `run.json`, the training state and the tokenizer, written as the
    call's state (FS-31)."""
    d = work / "checkpoint-out"
    d.mkdir(exist_ok=True)
    (d / RUN).write_text(json.dumps(run, sort_keys=True), encoding="utf-8")
    torch.save(state, d / STATE)
    tok.save(str(d / TOKENIZER))
    tar = work / "checkpoint-out.tar"
    with tarfile.open(tar, "w") as t:
        for name in (RUN, STATE, TOKENIZER):
            t.add(str(d / name), arcname=name)
    shutil.rmtree(d, ignore_errors=True)
    call.write_checkpoint(tar)
    tar.unlink()


def read_checkpoint(path, dest):
    """(run.json, the state's path, the tokenizer's path) of a checkpoint; one that cannot be read
    is one of another run, its `run.json` empty."""
    dest.mkdir(exist_ok=True)
    try:
        with tarfile.open(path) as t:
            for name in (RUN, STATE, TOKENIZER):
                with t.extractfile(name) as src, open(dest / name, "wb") as f:
                    shutil.copyfileobj(src, f, CHUNK)
        return json.loads((dest / RUN).read_text(encoding="utf-8")), dest / STATE, dest / TOKENIZER
    except (tarfile.TarError, OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}, dest / STATE, dest / TOKENIZER


if __name__ == "__main__":
    sys.exit(child(sys.argv[1]))
