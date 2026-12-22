"""Part 2: the calls of `train` and `pretrain`, and what came of them.

- **A call** is made by the client and awaited until it has ended. Its phrases are read by
  support/phrases.py; "that server" and "it" are the scenario's server, and "a server" is too,
  started when there is none. A changed call is the defined one, its changes over it. "The second
  server" is the last one that was started. A call that declares no tasks and is viewed has its
  run's last `view` as its answer (ends.py).
- **"A started server with that /state"** is started as the last one was, with its memory limit,
  on a copy of what it left in `/state`; the last one is ended first.
- **Digests** in an academia.json are bare hexadecimal; those of several artifacts are compared
  in any order.
- **FS-16's and FS-26's fields** are all looked for by the step that compares the result's
  `academia` with the artifact's academia.json, which both requirements have.
- **llama.cpp** loads a GGUF with the first of `llama-simple`, `llama-completion` and
  `llama-cli` the image has, and must exit 0.
"""
import json
import re

from behave import given, then, when

from support import data, mcp, phrases, weights
from support.containers import bind, run
from support.laid_out import hf_files, in_image
from support.outcomes import check, complaint

FIELDS = {
    "train": ("academia", "made", "base", "examples", "exampleCount", "sequenceCount", "lora.rank", "lora.alpha", "lora.targets",
              "lr", "epochs", "seed", "steps", "resumedFrom", "checkpointDiscarded", "loss.first", "loss.last",
              "device", "precision", "ggufType", "ggufLayers", "cacheFreed"),
    "pretrain": ("academia", "made", "base", "items", "shape.vocab", "shape.layers", "shape.hidden", "shape.heads",
                 "vocabAsked", "parameters", "lr", "warmup", "batch", "seed", "steps", "tokens", "separator",
                 "documents", "endOfText", "resumedFrom", "checkpointDiscarded", "tokenizerFrom", "loss.first",
                 "loss.last", "device", "precision", "ggufType", "ggufLayers", "cacheFreed"),
}
LLAMA = ("m=/data/model.gguf; "
         "if command -v llama-simple >/dev/null; then exec llama-simple -m $m -n 1 Hello; fi; "
         "if command -v llama-completion >/dev/null; then exec llama-completion -m $m -p Hello -n 1 -no-cnv; fi; "
         "if command -v llama-cli >/dev/null; then exec llama-cli -m $m -p Hello -n 1 -no-cnv; fi; "
         "echo 'the image has no completion program of llama.cpp' >&2; exit 127")


# --- the artifacts


@given('"{name}", the tiny weights')
def tiny(context, name):
    context.world.name(name, data.packed())


@given('"{name}", 8 training examples for the tiny model of different lengths, none above {limit:d} tokens, each an '
       'artifact of one JSON document')
def pairs(context, name, limit):
    made = data.pairs()
    lengths = data.lengths(made)
    assert len(set(lengths)) == 8 and max(lengths) <= limit, f"the examples' lengths are {lengths}"
    context.world.name(name, *made)


@given('"{name}", 4 text items, each an artifact')
def text_items(context, name):
    context.world.name(name, *data.texts())


@given('"{name}", one artifact of 8 training examples, one per line, its line {n:d} ending with a message from '
       '"user"')
def example_lines_one_bad(context, name, n):
    docs = [data.ends_with_user(i) if i == n else data.example(i) for i in range(1, 9)]
    context.world.name(name, data.lines(docs))


@given('"{name}", one artifact of 8 training examples, one per line')
def example_lines(context, name):
    context.world.name(name, data.lines(data.example(i) for i in range(1, 9)))


@given('"{name}", the tiny model packed with a chat template that opens an answer with a thinking tag unless '
       'thinking is off')
def thinking(context, name):
    context.world.name(name, data.packed(data.THINKING))


@given('"{name}", the tiny model packed with a chat template that raises when a conversation has no user message')
def needs_user(context, name):
    context.world.name(name, data.packed(data.NEEDS_USER))


@given('"{name}", 8 training examples, each beginning with a system message')
def system_examples(context, name):
    context.world.name(name, *[data.line(data.example(i, system=True)) for i in range(1, 9)])


@given('"{name}", the tiny weights padded past {mib:d} MiB with a file academia pack keeps under "{under}"')
def padded(context, name, mib, under):
    body = weights.changed(data.packed(), add={under + "padding.safetensors": weights.padding((mib + 4) << 20)})
    assert len(body) > mib << 20
    context.world.name(name, body)


@given('"{name}", an item {fault}')
def faulty_item(context, name, fault):
    context.world.name(name, {"of invalid UTF-8 bytes": b"\xff\xfe\xfa" * 100, "that is empty": b""}[fault])


@given('"{name}", one item of 3 documents, each after a line "---"')
def three_documents(context, name):
    context.world.name(name, data.documents(3, 8_000))


@given('"{name}", one item of 32 MiB of documents, each after a line "---"')
def big_item(context, name):
    context.world.name(name, data.big())


@given('"{name}", two training examples whose one sequence is of {a:d} and of {b:d} tokens, each an artifact')
def long_examples(context, name, a, b):
    context.world.name(name, data.long_example(a), data.long_example(b))


# --- academia pack


OPTIONS = {'with no "--gguf-type"': [], 'with "--gguf-type F16"': ["--gguf-type", "F16"]}


def packing(context, options=(), **kw):
    ran, tar = data.pack(options, **kw)
    context.world.note(ran=ran, tar=tar)


@when('"academia pack" is run on the files of the tiny model {option}')
def run_pack(context, option):
    packing(context, OPTIONS[option])


@given("the files of the tiny model with {removed} removed")
def files_without(context, removed):
    context.world.note(without="template" if removed == "its chat template" else phrases.quoted(removed)[0])


@when('"academia pack" is run on them')
def run_pack_on_them(context):
    packing(context, without=context.world.noted("without"))


@then('it exits {status:d}, its standard error naming "{name}"')
def exits_naming(context, status, name):
    ran = context.world.noted("ran")
    # Not as the end of another file's name: tokenizer_config.json is not config.json.
    assert ran.status == status and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", ran.err), ran.said()


@then("no file is written where the tar was to be")
def no_tar(context):
    assert context.world.noted("tar") is None, "academia pack wrote its tar"


@then('the tar it writes holds {names}')
def tar_holds(context, names):
    w = context.world
    assert w.noted("tar") is not None, f"it wrote no tar: {w.noted('ran').said()}"
    w.files = weights.members(w.noted("tar"), "the tar")
    for name in phrases.quoted(names):
        weights.part(w.files, name)


@then('its "academia.json" gives exactly "academia" as the version "academia --version" prints, "made" as "{made}", '
      '"base" as null and "ggufType" as "{kind}"')
def pack_document(context, made, kind):
    ran = run(["academia", "--version"])
    m = re.fullmatch(r"academia (\S+)\n?", ran.out)
    assert ran.status == 0 and m, f"academia --version gives no version: {ran.said()}"
    want = {"academia": m.group(1), "made": made, "base": None, "ggufType": kind}
    got = context.world.document()
    assert got == want, f"its academia.json is {got}, not {want}"


# --- the calls


@given('"{name}" is a call of "{tool}" with {given}')
def defined(context, name, tool, given):
    context.world.defined[name] = tool, phrases.with_given({}, given)[0]


def call_defined(context, name, text):
    """"the fine-tune" or "the pretraining" called, as `text` says."""
    w = context.world
    tool, args = w.defined[name]
    m = phrases.made(text)
    for changes in (m.group("before"), m.group("after")):
        if changes:
            args, bad = phrases.with_given(args, changes)
            w.define_bad(bad)
    server = w.again() if m.group("where").startswith("a started server") else w.a_server()
    call = (w.call_viewed if m.group("viewed") else w.call)(tool, args, server)
    if m.group("failed"):
        assert call.answer().get("isError") is True and call.meta().get(mcp.CLASS) == m.group("class"), (
            f"{tool} was answered {call.said()}, not an error with the class {m.group('class')}")


@given("the fine-tune {how}")
def fine_tune_given(context, how):
    call_defined(context, "the fine-tune", how)


@when("the fine-tune {how}")
def fine_tune(context, how):
    call_defined(context, "the fine-tune", how)


@given("the pretraining {how}")
def pretraining_given(context, how):
    call_defined(context, "the pretraining", how)


@when("the pretraining {how}")
def pretraining(context, how):
    call_defined(context, "the pretraining", how)


def call_tool(context, tool, given, server):
    args, bad = phrases.with_given({}, given)
    context.world.define_bad(bad)
    context.world.call(tool, args, server)


@when('"{tool}" is called on a server with {given}')
def call_on_a_server(context, tool, given):
    call_tool(context, tool, given, context.world.a_server())


@when('"{tool}" is called on that server with {given}')
def call_on_that_server(context, tool, given):
    call_tool(context, tool, given, context.world.the_server())


@when('"{tool}" is called on it {given}')
def call_on_it(context, tool, given):
    call_tool(context, tool, given, context.world.the_server())


@when('"answer" with the weights "{name}" and {n:d} cases is called on a server')
def answer_on_a_server(context, name, n):
    w = context.world
    w.name("cases", data.cases(n))
    w.call("answer", {"weights": phrases.Named([name], False), "cases": phrases.Named(["cases"], False)})


@when('"train" with {given} is called on a server')
def train_with_on_a_server(context, given):
    call_tool(context, "train", given, context.world.a_server())


@when("the same call is made on that server again")
def same_call(context):
    w = context.world
    w.call(*w.remake(), w.the_server())


@when('the same call is made on a started server with that "/state"')
def same_call_again(context):
    w = context.world
    w.call(*w.remake(), w.again())


@when('the same call without "{argument}" is made on a started server with that "/state"')
def same_call_without(context, argument):
    w = context.world
    tool, args = w.remake()
    assert argument in args, f"the call was not given {argument}"
    w.call(tool, {k: v for k, v in args.items() if k != argument}, w.again())


@when('the client asks "tasks/get" until the task has ended')
def asked_until_ended(context):
    # As every call of the client is (support/mcp.py, Call.finish).
    call = context.world.last()
    assert call.task is not None, f"the call was answered no task: {call.said()}"


@given('"{name}", the weights the pretraining answered on a server')
def named_weights(context, name):
    w = context.world
    call_defined(context, "the pretraining", "is called on a server")
    w.name(name, w.the_server().fetch(w.last().good().get("weights"), "the result at `weights`"))


@given("the weights the pretraining answered on a server")
def some_weights(context):
    call_defined(context, "the pretraining", "is called on a server")
    context.world.weights()


# --- what the weights hold


@then('the result names at "weights" a weights artifact whose "academia.json" equals the result\'s "academia"')
def document_is_results(context):
    w = context.world
    doc, call = w.document(), w.last()
    assert doc == call.structured().get("academia"), (
        f"the academia.json is {mcp.short(doc, 1200)}, and the result's {mcp.short(call.structured().get('academia'), 1200)}")
    missing = [f for f in FIELDS[call.tool] if phrases.at(doc, f) is phrases.ABSENT]
    assert not missing, f"the academia.json of {call.tool} gives no {', '.join(missing)}: {mcp.short(doc, 1500)}"


@then('the result names at "weights" a weights artifact')
def names_weights(context):
    files = context.world.weights()
    for name in ("hf/config.json", "hf/model.safetensors", "hf/tokenizer.json", "model.gguf", "academia.json"):
        weights.part(files, name)


def tokenizer(context):
    doc = weights.document(context.world.weights(), "hf/tokenizer.json")
    kind, vocab = phrases.at(doc, "model.type"), phrases.at(doc, "model.vocab")
    assert kind == "BPE" and isinstance(vocab, dict), f"the tokenizer's model is of type {kind!r}, not BPE"
    return len(set(vocab.values()) | {t["id"] for t in doc.get("added_tokens") or []})


def judged(context, wanted):
    w = context.world
    doc = w.document()
    problems = []
    for path, how, want in phrases.gives(wanted):
        got = phrases.at(doc, path)
        if how == "digest":
            want = mcp.digest_of(w.one(want))[7:]
        elif how == "digests":
            want = sorted(mcp.digest_of(b)[7:] for b in w.artifacts(want))
            got = sorted(got) if isinstance(got, list) and all(isinstance(g, str) for g in got) else got
        elif how == "tokenizer":
            want = tokenizer(context)
        elif how == "blocks":
            assert w.blocks is not None, "no step before this one read the GGUF's block count"
            if w.blocks != want:
                problems.append(f"the GGUF's block count is {w.blocks}, not {want}")
        elif how == "there":
            if got is phrases.ABSENT or not got:
                problems.append(f"it gives no {path}")
            continue
        if got is phrases.ABSENT:
            problems.append(f"it gives no {path}")
        elif not phrases.equal(got, want):
            problems.append(f"it gives {path} as {got!r}, not {want!r}")
    assert not problems, "; ".join(problems) + f": the academia.json is {mcp.short(doc, 1500)}"


@then('its "academia.json" gives {wanted}')
def its_document_gives(context, wanted):
    judged(context, wanted)


@then('the weights\' "academia.json" gives {wanted}')
def weights_document_gives(context, wanted):
    judged(context, wanted)


@then("its last loss is below its first")
def loss_falls(context):
    doc = context.world.document()
    first, last = phrases.at(doc, "loss.first"), phrases.at(doc, "loss.last")
    assert all(isinstance(x, (int, float)) for x in (first, last)) and last < first, (
        f"its loss is {doc.get('loss')!r}")


@then('its "hf/" holds no "{a}" or "{b}", and a "{model}" that differs from that of "{name}"')
def merged(context, a, b, model, name):
    files = context.world.weights()
    found = [n for n in files if n.startswith("hf/") and n.rsplit("/", 1)[-1] in (a, b)]
    assert not found, f"its hf/ holds {found}"
    base = weights.members(context.world.one(name))
    assert weights.part(files, f"hf/{model}") != weights.part(base, f"hf/{model}"), f"its {model} is the base's"


@then('the image\'s llama.cpp loads its "model.gguf" and completes 1 token')
def llama_loads(context):
    w = context.world
    folder = w.folder()
    (folder / "model.gguf").write_bytes(weights.part(w.weights(), "model.gguf"))
    ran = run(["/bin/sh", "-c", LLAMA], [bind(folder, "/data", True)])
    assert ran.status == 0, f"llama.cpp did not load the model and complete 1 token: {ran.said()}"


@then('its "parameters" equals the count of the parameters in its "{name}"')
def parameters(context, name):
    want = weights.parameters(weights.tensors(weights.part(context.world.weights(), name)))
    got = context.world.document().get("parameters")
    assert phrases.equal(got, want), f"its academia.json gives parameters as {got!r}; {name} holds {want}"


@then('its "hf/tokenizer.json" is a BPE of fewer than {n:d} tokens')
def tokenizer_below(context, n):
    assert tokenizer(context) < n, f"the tokenizer has {tokenizer(context)} tokens"


@then('its "hf/tokenizer.json" is a BPE of {n:d} tokens')
def tokenizer_of(context, n):
    assert tokenizer(context) == n, f"the tokenizer has {tokenizer(context)} tokens, not {n}"


@then('the embedding in its "{name}" has as many rows as the tokenizer has tokens')
def embedding_rows(context, name):
    shapes = weights.tensors(weights.part(context.world.weights(), name))
    found = {n: s for n, s in shapes.items() if n.endswith("embed_tokens.weight")}
    assert len(found) == 1, f"{name} holds no one embedding: {sorted(shapes)[:10]}"
    (shape,) = found.values()
    assert shape[0] == tokenizer(context), f"the embedding is {shape}; the tokenizer has {tokenizer(context)} tokens"


@then('the "model.gguf" of its weights holds a tensor of every layer below its block count, and of none at or above '
      'it')
def gguf_layers(context):
    w = context.world
    gguf = weights.Gguf(weights.part(w.weights(), "model.gguf"))
    problems = gguf.layer_problems()
    assert not problems, "; ".join(problems)
    w.blocks = gguf.blocks()
    w.note(gguf=gguf)


@then('it has no "{key}"')
def gguf_has_no(context, key):
    found = [k for k in context.world.noted("gguf").meta if k.rsplit(".", 1)[-1] == key]
    assert not found, f"the GGUF has {found}"


# --- statuses, as a task's reader is shown them (BS-29)


@then('the statuses name the steps {steps} of {total:d}, in that order, before the task\'s status is "{status}"')
def statuses_name(context, steps, total, status):
    call = context.world.last()
    ended = next((i for i, (s, _) in enumerate(call.seen) if s != "working"), None)
    assert ended is not None and call.seen[ended][0] == status, f"the task showed {call.seen}"
    shown = [re.match(rf"step (\d+) of {total}, loss \S+", m or "") for _, m in call.seen[:ended]]
    named = [int(m.group(1)) for m in shown if m]
    wanted = [int(n) for n in re.findall(r"\d+", steps)]
    rest = iter(named)
    assert all(n in rest for n in wanted), (f"before it was {status} the task's statuses named the steps {named}, "
                                            f"not {wanted} in order: {call.seen}")


# --- a started server's processes (BS-45)


@then("no training process is left in the container")
def no_training_process(context):
    container = context.world.the_server().container
    left = {k: v for k, v in container.processes().items() if k[0] != container.init()}
    assert not left, f"besides the server these processes are left: {[p['command'][:200] for p in left.values()]}"


# --- complaints


@then('the answer is a complaint whose reason holds "{word}"')
def complaint_holding(context, word):
    call = context.world.last()
    reason = complaint(call)["reason"]
    check([] if word in reason else [f"its reason does not hold {word!r}"], call)


# --- what Transformers and llama.cpp make of a text (BS-36)


TEXTS = {
    'the first item of "text4"': lambda: data.texts()[0].decode(),
    "a line of English prose": lambda: data.PROSE,
    "the string of 64 printable characters drawn from seed 7": data.printable,
}


@when('{text} is tokenized by the image\'s llama.cpp from their "model.gguf" and by Transformers from their "hf/"')
def tokenized(context, text):
    w = context.world
    files = {"model.gguf": weights.part(w.weights(), "model.gguf"), **hf_files(w.weights()),
             "text.txt": TEXTS[text]().encode("utf-8")}
    # Neither program is told to leave a start-of-text token out: none may be added by default.
    hf = in_image(w, files, (
        "import json\n"
        "from transformers import AutoTokenizer\n"
        "t = AutoTokenizer.from_pretrained('/data/hf')\n"
        "s = open('/data/text.txt', encoding='utf-8', newline='').read()\n"
        "print(json.dumps([t(s)['input_ids'], t(s, add_special_tokens=False)['input_ids']]))\n"))
    llama = in_image(w, files, "", ["llama-tokenize", "-m", "/data/model.gguf", "--ids", "-f", "/data/text.txt"])
    lists = re.findall(r"\[[\d,\s]*\]", llama.out)
    assert lists, f"llama-tokenize printed no token ids: {llama.said()}"
    w.note(hf=json.loads(hf.out.strip().splitlines()[-1]), llama=[int(n) for n in re.findall(r"\d+", lists[-1])])


@then("the two give the same token ids, neither adding a start-of-text token")
def same_ids(context):
    (default, bare), llama = context.world.noted("hf"), context.world.noted("llama")
    assert bare, "Transformers gives no token"
    assert default == bare, f"Transformers adds tokens of its own: {default[:5]} and {bare[:5]}"
    at = next((i for i, (a, b) in enumerate(zip(llama, bare)) if a != b), min(len(llama), len(bare)))
    assert llama == bare, (f"llama.cpp gives {len(llama)} ids and Transformers {len(bare)}; they differ from "
                           f"number {at}: {llama[at:at + 8]} and {bare[at:at + 8]}")
