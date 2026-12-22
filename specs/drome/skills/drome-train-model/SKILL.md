---
name: drome-train-model
description: Train a model on drome, the workflow engine this session drives, with academia, from a task a person says in plain words, and register the weights as a Model's next version. Use when the person wants a model that does a task better than the ones they have, by fine-tuning a Model drome holds or by pretraining a tiny model from a corpus a program writes. Writes the held-out cases and their Checks before anything trains, keeps them out of the training data and sets them on the policy; gets the data in with dataset_import and drome dataset import, and a base's weights with academia pack, never handling a token; sizes each run from drome's hosts; keeps every manifest in a file and applies it only on the person's yes; follows the registration's comparison and answers it only with the owner's own answer.
---

# Training a model on drome

drome trains a model with academia, a tool server whose command `academia serve` serves six
tools: `train` fine-tunes a Model's weights with LoRA, `pretrain` learns a tokenizer and a small
decoder from a corpus, `answer` answers held-out cases with trained weights, `validate` names
every example or text item a run would refuse, and `view` and `cancel` follow a run. On drome they
are the calls of one Tool, `academia`, installed from academia's own template, and a node trains
by calling `academia.train`, as "The node that trains" says. An effect node then registers the
weights as the Model's next version, and drome runs the new version beside the current one on
held-out cases before the owner is asked to allow it. Training takes hours of a host's GPU and
memory, and a model is worth having only if it beats what the project has on cases it never saw,
so this skill settles how the model is judged first, sizes every run from the host, and keeps the
person's yes before each apply. Work through the steps in order, through drome's MCP tools. Ask
rather than guess.

Give the person a task only once they have agreed to it: say what it asks of them, and wait for their yes.

## Where the files go

Every manifest you write is a file under `drome/` in the folder this session works in, unless the
person asks for another path: one file for each object, named after it, `<name>.yaml`, in the
folder for its kind, `drome/jobs/`, `drome/schedules/`, `drome/datasets/`, `drome/models/`,
`drome/checks/`, `drome/tools/` or `drome/policies/`. A name is unique only within its kind. To
change an object, change its file and apply that file alone.

## 1. Ask what the model must do

Ask the person, in their own words, what the model must do, what it is given and what it answers,
with two or three real examples. Then help them choose the way:

- **A fine-tune** of a Model drome has, the usual way: a pretrained base already knows language,
  which a tiny model cannot learn from its own corpus. `academia.train` reads the Model's
  `weights` and a Dataset of examples, each a JSON object of `messages` in chat form, with at
  least one message from `user` and an answer last.
- **A tiny model from scratch**: for a narrow, formal language with a mechanical check, such as a
  manifest format or a small query language. A program of the person's, run as a program node,
  writes the corpus; `academia.pretrain` learns from it; and a second job fine-tunes the result on
  examples of the task, as a fine-tune does.

Read what the project holds: `objects` with no arguments lists its Models, Datasets, Checks,
Tools and policy; `object` reads one, such as a Model's `weights`, `contextWindow` and `price`.
If it is refused `project-required`, ask which project the model is for, and pass it as
`project` from then on, and in each manifest's `metadata.project`.

## academia on drome

If the project has no Tool `academia`, the owner installs it, once, from academia's image:

```
drome install --image academia:<version> --state-mib 8192 --spec drome/tools/academia.yaml -- academia serve
```

or the tool `install` with the same, `stateMiB` among its arguments. drome reads academia's
template and this skill from the server, and keeps them by digest. `--state-mib` gives a run
somewhere to keep its checkpoint. The `--spec` file gives what else is the owner's, not
academia's:

```yaml
# drome/tools/academia.yaml: what the owner adds to academia's template at install
resources: { gpus: 1, gpuKind: arc, cpus: 4, memoryMiB: 16384, diskMiB: 30000, maxWaitSeconds: 600 }
maxRunSeconds: 14400
```

The image is `academia:<version>` for an `xpu` GPU and `academia:<version>-cuda` for a `cuda`
one: name the one whose backend the host's GPU declares. A Tool's `resources` hold for each of
its calls, so a Check that only validates a file would wait for a GPU. For `validate` with no
GPU, the owner applies a second Tool from a manifest. It is not a second install, which drome
refuses, since both would serve this skill:

```yaml
# drome/tools/academia-cpu.yaml: validate alone, with no GPU
apiVersion: drome/v0
kind: Tool
metadata: { name: academia-cpu, version: 1 }
spec:
  server: { image: "academia:<version>", command: [academia, serve] }
  calls:
    validate: { class: reads }
  resources: { cpus: 1, memoryMiB: 1024, maxWaitSeconds: 600 }
```

drome reads such a Tool's definition once, when it is applied, and does not compare it with its
server later.

## Before anything trains

The cases that judge the model come first, before any training data is made, so that nothing the
model trains on decides whether it is kept: no job that calls `academia.train` or
`academia.pretrain` is applied before these steps.

1. **Choose who writes the held-out cases**, eight to twenty inputs of the task, each with what a
   right answer must hold. Tell the person the ways and choose with them:
   - written with the person, from their own examples;
   - drafted by you, then kept or dropped by the person, case by case;
   - drafted by a job's model from the material, then kept or dropped by the person, case by case;
     the material each case came from is then kept out of training.
2. **Put them in a Dataset labelled `evaluation-only`**, one item a case: a JSON object whose
   `messages` hold the request as the trained model will be asked it, its system prompt among
   them, with whatever its judge needs. No training node can read such a Dataset.
3. **Choose how they are judged**, with the person: there is no default. Each Check declares
   `cases`, that Dataset, and a `call` of `academia.answer`, which loads the weights once and
   answers every case; its `judge` then judges each answer:

   ```yaml
   apiVersion: drome/v0
   kind: Check
   metadata: { name: held-out, version: 1 }
   spec:
     cases: held-out-cases
     call: { tool: academia.answer, output: weights, cases: cases }
     judge: { program: { image: tools:1.2, command: [python3, /judge.py] } }
   ```

   - **a program you write**, `judge: {program: {image, command}}`. Exact, and free, where a
     right answer can be checked mechanically. It reads the answers from
     `/run/drome/answers.jsonl`, one line a case, `{"case": <item number>, "answer": <text>}`.
     The cases are in no file: it reads them with `drome-input`, which is on the unit's path.
     `drome-input list` prints one line a case, tab-separated, the Dataset, the item's number,
     its path and its digest, and `drome-input read <dataset>/<number>` prints that item. It
     writes one line for every case to `/run/drome/results.jsonl`,
     `{"case": <item number>, "result": "pass" | "fail" | "undecided", "why": <text>}`; a case
     with no line is the Check's error. Keep what a right answer is in the case, never in the
     program:

     ```python
     import json, subprocess
     def run(*a): return subprocess.run(a, capture_output=True, text=True, check=True).stdout
     want = {}
     for line in run("drome-input", "list").splitlines():
         dataset, number, path, digest = line.split("\t")
         want[int(number)] = json.loads(run("drome-input", "read", f"{dataset}/{number}"))["expect"]
     with open("/run/drome/results.jsonl", "w") as out:
         for line in open("/run/drome/answers.jsonl"):
             a = json.loads(line)
             got = a["answer"].strip()
             out.write(json.dumps({"case": a["case"], "result": "pass" if got == want[a["case"]] else "fail",
                                   "why": f"expected {want[a['case']]}, got {got[:80]!r}"}) + "\n")
     ```

   - **a judge Model**, `judge: { model: <name>, instructions: <what passes> }`, where it takes
     judgment: a Model the policy allows for the weights' labels, never the Model being trained;
   - **a person**, `judge: { person: owner }` or `session`, given every case of a comparison in
     one question, both versions' answers side by side. That is much to ask: say so, and choose it
     only on the person's yes.
4. **Keep them out**: a held-out case is never in the training data, nor any input close to it.
   When the examples or the corpus come from a program, give the program the held-out inputs to
   leave out, and check each case's input against the training items before you go on.
5. **Try the Checks first**, as a dry run: a job judging the base's weights with each Check,
   before training depends on it. It finds a broken case or judge before hours of training, and
   gives the current version's score. It is your choice, and usually worth it. The job has one
   program node, which reads the Model's weights and hands them over as its answer, with the
   Check on its output:

   ```yaml
   - name: base
     executes: program
     program:
       image: tools:1.2                # any image on drome's host that has a shell
       command:
         - sh
         - -c
         - |
           set -e
           name=$(drome-input list | head -n 1 | cut -f 1)   # the fields are tab-separated
           drome-input read "$name" > /work/weights.tar
           drome-output answer /work/weights.tar             # a program node ends with its answer
     inputs:
       - { model: base }
     output: { strength: executable, checks: [held-out] }
     requests: none
     resources: { cpus: 1, memoryMiB: 1024, diskMiB: <the weights' size and half more>, maxRunSeconds: 900 }
   ```

   A base that fails the Check, as an untrained one does, leaves the node asking `retry` or
   `fail`. Read each case's result from the job's log, tell the person the score, and on their
   word answer `fail`: the job then ends `failed`, which is the right end for it. Tell the
   person so beforehand.
6. **Set them on the policy**: the policy the training job runs under gets an `adoption` entry for
   the Model, `kind: Model`, its `name`, a `margin`, the number of cases more the new version must
   pass than the current one (1 unless the person says otherwise), and `cases`, one
   `{check: <name>}` each. Passes are counted case by case across its Checks. A Model with no
   version yet needs none, and its first version is compared with nothing. Change the project's
   policy as its next version, keeping every line it has. The question that offers the new
   version waits as long as the policy's `questions: {deadlineSeconds, onExpiry}` says, and one
   hour when the policy has no such line: ask the person how long they want, and propose a day,
   `questions: { deadlineSeconds: 86400, onExpiry: fail }`.
7. **Say them to the person** in words: each case's input and what it expects, how each is judged,
   and the margin.

- `academia.answer` runs in academia's unit, with the Tool's resources: the GPU, and the scratch
  space the whole weights unpack into. A judge program runs after it, in a unit of its own, with
  the Check's `resources`.
- Put the cases in one Check, which reports a result for each case: a contract stops at its first
  failing Check, so a Check a case gives one case's score.

Keep every manifest in its file, as "Where the files go" says. Show each file to the person, and
call `apply` with its text only after the person says yes. Anything else is a no: change the file
as they say and show it again. `apply` answers each object `admitted` or `refused`, with every
reason: tell them each reason in plain words, and correct the file with them.

## Getting the data in

Every item a training reads is in a Dataset. A Dataset of the person's own data, or of an open
model, declares `public` labels,
`labels: {confidentiality: {level: public}, use: [], integrity: trusted}`, unless the person says
it is not public: one declaring none gives the weights trained from it the most restrictive
labels.

- **Items this session holds**: training examples, corpus documents and the held-out cases'
  inputs are added with `dataset_import`, giving `dataset` and `text`, one item a call, each at
  most 1 MiB of UTF-8 text. An item is never changed; a Dataset only gains items.
- **Files on drome's host**, larger than 1 MiB or many: the owner runs one line on drome's host,
  `drome dataset import <name> <file>...`, which you give them with the Dataset's name and the
  files' paths. Tell them it streams each file, whatever its size.
- **Items a job makes**: a node that `executes: append`, with `appendsTo` the Dataset, adds its
  inputs to it, by reference, in one append: no program and no unit. A program node that writes
  the corpus hands its items to such a node.
- **Check the data before a run spends a GPU on it**: a Check whose `call` names
  `academia.validate`, or `academia-cpu.validate` where there is a Tool `academia-cpu` with no
  GPU, as above, so that the Check waits for none. Its `arguments`, `{kind: chat}` for training
  examples or `{kind: corpus}` for a corpus, say how the file is read; it names every item the
  run would refuse, each with its reason.
- **A base's weights**: when the base Model declares no `weights`, add them as its next version
  before anything trains. The owner packs them on drome's host with `academia pack`, from a
  Hugging Face model's files the owner has already downloaded, run in academia's image; the
  archive it writes is added to a Dataset of its own with `drome dataset import <name>
  <file>...`, and its item's digest is the `weights` of the Model's next version. You cannot
  read a Dataset's items: the owner's line prints the digest, so ask them to paste what it
  printed, and confirm the digest with `artifact`. A Model that is only trained and judged
  needs no `endpoint` and no server: `academia.answer` answers the cases from the weights.
  Declare an `endpoint` only if a server already serves the same model and the person wants to
  use it in jobs. Apply that version from its file under `drome/models/` on the person's yes.
- **Never a token**: you never ask for or accept a Hugging Face token, nor any password or key;
  the owner downloads the files with their own. If the person offers one, tell them to keep it.
- **A corpus** for `pretrain` is cut into items of a few MiB each, or read one document a line
  with the argument `separator`, so that no item is held whole in memory.

## The node that trains

A node trains by calling `academia.train` or `academia.pretrain`. It is a program node whose
command is `drome-call`, granted the Tool `academia`:

- **The training runs in the Tool's own unit**, with the Tool's `resources`, so the node itself
  needs no GPU and little memory.
- **Its inputs** are given with `--input <argument>=<name>`: for `train`, `model`, the Model, and
  `examples`, the Dataset; for `pretrain`, `text`. A Dataset is given as the list of its items.
- **Its options** are the call's arguments, in a JSON file the command names: `steps`, `rank`,
  `max_seq_len`, `checkpoint_every`, and so on, each as the tool's own description says.
  `train` trains each answer of a chat as a sequence of its own, with every message before it as
  its prompt. A step trains one sequence, an epoch trains each of them once, and `max_seq_len`
  is the limit of each. An answer before the first `user` message is not learnt. A chat of
  several turns trains its earlier turns again with each later answer, so it takes much longer
  than its length says: the trial run shows how long.
- **Its output** is published with `--output <field>`: `weights`, or `report` for a trial run.

```yaml
- name: tune
  program:
    image: tools:1.2                # any image on drome's host that has a shell
    command: [sh, -c, "cd /tmp && printf '%s' '{\"steps\": 400, \"checkpoint_every\": 50}' > args.json && drome-call --input model=base --input examples=pairs --output weights academia.train args.json"]
  tools: [academia]
  inputs:
    - { model: base }
    - { dataset: pairs }
  output: { strength: executable, checks: [weights-there] }   # a Check the project has
  resources: { maxRunSeconds: 14700 }
```

The node writes its arguments under `/tmp`: a unit's working directory is read-only. A node that
needs less than the Tool's `resources` for its call declares `toolResources` for it, by the
Tool's name. A failure of the tool ends the node's attempt with the tool's own class and reason,
and an item the tool refuses is asked about as a complaint about that input.

## A trial run first

Before the full run, apply the same training node with `trial: 3` among its call's arguments and
`--output report` in place of `--output weights`, as a job of its own, on the person's yes. It
trains three steps on the three longest sequences, merges and converts as the full run will, and
answers `trial.json` in place of weights. It reads and writes no checkpoint. Size the full run
from what it measured, not from a guess:

- `memory.peakMiB` is the most the Tool's unit held: propose the full run's `memoryMiB` from it,
  with a quarter more.
- `stepSeconds.longest` times the steps, plus `saveSeconds` for each checkpoint and for the end,
  is the time: propose `maxRunSeconds` from it, with room to spare.
- `overLimit` lists every sequence longer than `max_seq_len`, each with its item, its line where
  it has one, the `message` that is its answer, counted from 0, and its tokens:
  shorten or drop those with the person, or raise the limit and try again, before the full run
  stops at the first of them.
- A trial that ends with a step that did not finish names the tokens of that sequence: that length
  does not train on this host. Lower `max_seq_len` below it, and run the trial again.

Give the trial the `memoryMiB` and `maxRunSeconds` you would have guessed, as the node's
`toolResources`; it is minutes, not hours, and its report corrects them.

## What a run takes

Read the host before proposing anything: `hosts`, with no arguments, gives each host's CPUs
(`cpus`), memory (`memoryMiB`), scratch space (`diskMiB`) and GPUs, each with its kind, its facts
and its backend, and what of them is free. Then propose the Tool's `resources`, which are the
run's: the node that calls it only waits.

- `gpus: 1` and a `gpuKind` the host has, from `hosts`; a run on the CPU only when the person
  chooses it, with `device: cpu` among the arguments and no GPU on the Tool.
- `memoryMiB`: from the trial run's `memory.peakMiB`, with a quarter more; for a pretrain, about
  80 bytes a parameter plus 2 GiB.
- `diskMiB`: the scratch space at `/work`, about three times the base's size.
- `maxRunSeconds`, the Tool's own and not among its `resources`: from the rates measured on that
  host for a model of that size, with room to spare; the node's own `maxRunSeconds` a little
  longer, since it waits for the call. And `--state-mib` at the install, where the run keeps its
  checkpoint, so that a run cut by its limit is carried on from its last checkpoint and not begun
  again.
- Lengths: measure every sequence in tokens, with the base's own tokenizer, never from characters
  or words; the trial run does.
- Read `hosts` for the GPU's facts: on an integrated GPU its buffers are the host's memory and
  count in the unit's `memoryMiB`.
- The host's other services: what else holds the host's memory or its GPU, from `hosts` and from
  what the person knows; agree with the person what is stopped before applying, since a model
  server on the same GPU can stall a training.
- `step_timeout`: a step that does not finish in 600 seconds ends the run with a reason naming
  the step and its sequence's tokens, and the node asks a person; raise it only for a model whose
  honest steps are longer, as on the CPU.
- The first checkpoint: say when it is due, from the trial's `stepSeconds`, and look for it then,
  in the call's status in the job's log, `step <n> of <total>, loss <loss>`, which changes at
  each checkpoint; a run with no first checkpoint by twice that time is not training, whatever
  its state says.
- A failed training: answer its question `retry` and it resumes from its last checkpoint, which
  the Tool's state kept. A call with any argument or input changed finds no checkpoint and
  starts again, so settle `step_timeout` and `checkpoint_every` before the full run.
- `cpus`, and `maxWaitSeconds` for how long it may wait for them.

Propose nothing the host cannot give: drome refuses a node that asks for more than a host has.
When the host's free memory is short, say which of the host's services hold it, from what the
person knows of them, and that the owner frees it by stopping them; the session never stops them.
A node refused or ended `gpu-probe-failed` names the image and the GPU's facts: tell the person
the reason as drome gives it, since the image does not run on that GPU as it is.

## Registering it

The training job ends in an effect node that registers the weights: it declares
`registers: {kind: Model, name: <the Model>}`, reads the training node's weights artifact as its
input, and calls `drome_register` with the artifact's digest as `reference`. For a Model's first
version the call also carries `contextWindow` and `price`, which drome refuses the call without.
Its program first reads `answered` from its attempt (`GET /v1/attempt`): an attempt started by
the owner's answer finds the question and answer there, hands them over and registers nothing
again. This node does it, in any image that has Python:

```yaml
- name: register
  executes: program
  touches: effect
  registers: { kind: Model, name: <the Model> }
  program:
    image: docker.io/library/python:3.13-slim
    command:
      - python3
      - -c
      - |
        import http.client, json, socket, subprocess, sys
        class Unix(http.client.HTTPConnection):
            def connect(self):
                self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self.sock.connect("/run/drome/drome.sock")
        token = open("/run/drome/token").read().strip()
        c = Unix("drome")
        c.request("GET", "/v1/attempt", headers={"Authorization": "Bearer " + token})
        attempt = json.loads(c.getresponse().read())
        if attempt.get("answered") is not None:
            with open("/tmp/answer.json", "w") as f:
                json.dump(attempt["answered"], f)
            subprocess.run(["drome-output", "answer", "/tmp/answer.json"], check=True)
            sys.exit(0)
        lines = subprocess.run(["drome-input", "list"], capture_output=True, text=True, check=True).stdout
        digest = lines.splitlines()[0].split("\t")[1]    # the training node's weights
        with open("/tmp/reg.json", "w") as f:
            json.dump({"reference": digest}, f)          # a first version: contextWindow and price too
        r = subprocess.run(["drome-call", "drome_register", "/tmp/reg.json"], capture_output=True, text=True)
        print(r.stdout, r.stderr, file=sys.stderr)
        if r.returncode != 0:
            sys.exit(r.returncode)
        with open("/tmp/registered.txt", "w") as f:
            f.write(r.stdout or "registered " + digest + "\n")
        subprocess.run(["drome-output", "answer", "/tmp/registered.txt"], check=True)
  inputs:
    - { from: <the training node> }
  output: { strength: executable, checks: [<a Check the project has>] }
  resources: { cpus: 1, memoryMiB: 256, maxRunSeconds: 600 }
```

Every program node ends by handing over its answer, `drome-output answer <file>`: a node that
exits without one fails its attempt. Give the job a deadline that covers the training, the
comparison and the time the question may wait.

While it runs, follow the job with `view` and `show` `status`, as `drome-create-job` follows one,
reading `requests` while you wait on the person too. drome runs the new version beside the
current one on every adoption case:

- **A Check judged by a person**: one question holds every case, both versions' answers side by
  side. Relay it to the person it is offered to, and respond with their results alone.
- **It did not beat the current one**: the registration closes `did-not-beat`, and the owner is
  never asked. Tell the person, with both versions' passes, case by case.
- **It did**: a question to the owner waits. Find it with `requests`, and show the person both
  versions' passes on each case. Respond with `response`, `allow` or `deny`, only with the
  owner's own answer, given in chat, and with `as` `owner`. Never answer it yourself. Tell the
  person when the question expires. The owner may give their answer ahead, with its condition,
  such as "allow it if it passes 10 or more": then answer with it only when the comparison
  meets the condition, and otherwise show the results and wait.
- **The question expired**: it takes no answer, and the job ends `failed`. Nothing is lost:
  apply the same training job again, on the person's yes. drome reuses the training's weights
  and runs only the comparison again, then asks anew.

At the outcome, `view` with `show` `result`, and `artifact` with the digest it gives. A version
the owner allowed is used by its `name@version`, such as `repair-tiny@2`, in any node's `model`.

## What this skill uses

- `objects`: what the project holds, its Models, Datasets, Checks, Tools and policy
- `object`: one Model's `weights`, `contextWindow` and `price`, or a Dataset's labels
- `install`: academia installed as a Tool from its template, by the owner
- `hosts`: each host's CPUs, memory, scratch space and GPUs, and what of them is free
- `dataset_import`: one item of at most 1 MiB added to a Dataset
- `apply`: the Checks, policy, Datasets, Models and jobs, each from its file, only on the person's yes
- `view`: the job as it runs, with `show` `status`, and at its outcome its `result`
- `requests`: the registration's question to the owner
- `response`: that question answered with the owner's own answer
- `artifact`: what the job delivered, by the digest its `result` gives
- `drome install --image <image> -- academia serve`: run by the owner, to install academia
- `drome dataset import <name> <file>...`: run by the owner on drome's host, for files and packed weights
- `drome apply <file>...`: run by the person, to apply a file themselves
- `drome hosts`: run by the person, to read the hosts themselves
