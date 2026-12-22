# academia — design

**Status: the design of academia's move to a repository of its own, its choices made by the
owner, 2026-11-25 to 2026-11-29 (drome's OPEN.md, OQ-79). Built in batch `move`, closed
2026-12-02 ("As built", below), and released as 0.10.0 the same day. Batch `train-skill`,
the skill's text of `specs-v7`, closed 2026-12-18.** How the work is done
is in [METHOD.md](METHOD.md).

## What academia is

academia trains models. It fine-tunes a base model on chat examples, pretrains a tiny model on
text, answers cases with a trained model, and checks a training file before a run spends a GPU
on it. It runs in an image with a GPU's software stack: Intel Arc (SYCL, XPU) or NVIDIA (CUDA).

It is a **tool** in drome's sense: a server of the Model Context Protocol (MCP), `academia
serve`, and a few commands, and nothing else. drome calls it through a `Tool` manifest, and any
other MCP client can call it with no drome. Its contract is drome's tool specification,
`specs/TOOLS.md` in drome's repository.

academia was built in drome's repository, under `code/academia`, from 2026-10 to 2026-11, up to
its version 0.9.1; this repository was split from there with that history (choice G).

## Decided

- **A repository of its own** (the owner, 2026-11-25; OQ-79, 7b): academia moves alone, as
  panorama did; the agora stays drome's.
- **academia knows drome nowhere** (2026-11-25, 4a): what it did through drome's unit protocol, it
  does as calls a drome makes. A drome Check calls a Tool (drome's area 12.1, built 2026-11-29 in
  batch check-call), and a drome node appends its inputs to a Dataset itself (area 12.2).
- **Its own specs, tester and coder, with TOOLS.md and `drome tool check` as its gate**
  (2026-11-25, 2a+2c).
- **drome takes a release, pinned by digest** (2026-11-25, 3a "with overrides"):
  `DROME_ACADEMIA_IMAGE` still names another image for a branch or a run by hand. **A release
  opens the pin-bump pull request in drome** ("Automatic bump PR"; 2026-11-28, D (a)).
- **`corpus` and `check`'s manifest forms leave** (2026-11-28, B (b)): they wrote and judged
  drome Job manifests against a copy of drome's schema, which a released academia would have
  carried stale.
- **academia serves `drome-train-model`** (2026-11-28, C (a)), the skill that teaches a session
  to train with academia on a drome; it leaves drome's binary.
- **A fresh start** (2026-11-28, E): "the examples will be restarted from scratch after academia
  moved, we do not need to keep any compatibility". Nothing is kept for what leaves.
- **The method's choices F to K** (2026-11-29): in [METHOD.md](METHOD.md), "Chosen".
- **Each answer of a chat is trained as a sequence of its own** (2026-12-01, question 1: "b"),
  after exactly the prompt it would be given. A chat laid out once cannot be, where its template
  writes an earlier answer otherwise once more messages follow it, as Qwen's do. The cost, the
  earlier turns trained again with each later answer, is taken. A step is a sequence (FS-67).
- **The rest of `specs-v5`'s questions** (2026-12-01): files named by their paths are copied in
  the run and compared by path (2a); one level of lists within a list (3a); runs of the same
  model and examples go on sharing a checkpoint (4a); a chat template that is missing or broken
  is the weights' fault (5a); academia's own failures are `transient` (6a); copies under `out/`
  in place of links (11); a model with no context before its first answer is `capability`, on a
  GPU and the CPU alike (12); a process killed at the memory limit is `budget` (13a); and a
  server that starts removes what ended ones left, by their ids and locks (14a), so a folder
  several hosts share over a network is not supported. Questions 7 to 10 wrote down what the
  code did.

## The tools of `academia serve`

| Tool | What it does |
|---|---|
| `train` | fine-tunes a base model's weights on chat examples, as LoRA merged back, and answers the weights |
| `pretrain` | pretrains a small model from text items, and answers the weights |
| `answer` | given weights and cases, loads the model once and answers each case greedily (a judging call, T-17) |
| `validate` | given a file and its kind, names every example `train`, or every text item `pretrain`, would refuse (a judging call, T-17) |
| `view`, `cancel` | follow and cancel a run, for a client that declares no tasks |

So a drome Check that judges trained weights on cases names `call: {tool: academia.answer,
output: weights, cases: cases}`, with a model, a person or a program as its judge; one that
judges a training file names `academia.validate`; and a drome node that `executes: append` adds
items to a Dataset. None of it needs academia to know drome.

`train`, `pretrain` and `answer` run as tasks (TOOLS.md, T-6). `validate` ends in the call.

## The commands

- `academia serve [--http HOST:PORT] [--state DIR] [--device D] [--files DIR]`: the server, over
  HTTP or, with no `--http`, over standard input and output.
- `academia pack HF_DIR OUT [--gguf-type T]`: a weights artifact from a Hugging Face folder.
- `academia validate --kind chat|corpus [--separator LINE] FILE`: `validate`'s judgement, for a
  person; FILE is required.
- `academia probe`: the GPU proven against the CPU, and its facts printed.
- `academia --version`.

Gone with the move: `check` in its three forms, `append`, the library `unit.py`, the tool
`corpus`, and the copy of drome's `SCHEMA.yaml` both images held.

## Where drome's names still show, and why

- The `_meta` keys `drome/class`, `drome/complaint` and `drome/idempotencyKey` are TOOLS.md's
  names (T-5, T-8, T-11): every tool that keeps the specification uses them.
- `/artifacts`, `/out`, `/state` and `/run/tool/resources.json` are TOOLS.md's convention for a
  tool that a client starts (T-13).
- The image labels `org.drome.gpu.backend`, `.userspace` and `.probe` tell a drome which GPU the
  image can use. drome's batch 3 of the move makes them a rule of TOOLS.md; until then academia
  keeps them as they are.
- `build.py` imports what it builds into a containerd namespace: `drome` when none is named, as
  a machine that runs a drome wants; `--namespace` names another, which CI does
  (`academia-ci`).

## What academia serves for drome

- **`drome://tool.yaml`** (T-15): one Tool, `academia`, listing its calls, each `reads`: academia
  publishes nothing outside itself, and a run changes nothing that a cancel cannot stop. It
  names no image, resources or labels: those are the installing owner's.
- **`skill://drome-train-model/`** (T-16): the skill, moved from drome's binary and written for
  the calls: Checks with `academia.answer` and `academia.validate`, an append node for the data.

## The images

- **`academia:<version>`**, for Intel Arc: Ubuntu 24.04 pinned by digest, PyTorch's XPU build,
  Level Zero, and llama.cpp's completer built for SYCL beside its CPU build.
- **`academia:<version>-cuda`**, for NVIDIA: PyTorch's CUDA build, and the completer for CUDA.
- Both are built by `build.py` from their Containerfiles, with no image builder, in zstd
  layers (about 2.4 GiB for Arc, 2.7 GiB for CUDA at 0.9.1). The version is `pyproject.toml`'s.

## Releases

The first release is `academia-v0.10.0`: its interface loses `check`, `append` and `corpus`, so
it is not a patch of 0.9.1. A tag `academia-v<version>` on main builds both images, keeps each as
a `ctr` archive with `SHA256SUMS` and the image digests (choice J), pushes both to
`ghcr.io/juanpons/academia` (since 2026-12-22), and opens the pull request in drome that moves
drome's pin. drome's pin file, `tools/academia.pin`, is made by drome's batch
3 of the move, with 0.10.0 as its first value; the bump pull request is first exercised at the
release after it.

## As built

What was built in drome's repository, up to 0.9.1, is in drome's `specs/ARCHITECTURE.md`, the
sections that name academia.

### Batch `move`, closed 2026-12-02

Parts 1 to 4, BS-1 to BS-79 and BS-83 to BS-109, on `specs-v4` and then `specs-v6`. It was
built in two pull requests, 2 (`564a7c9`) and 4 (`1ee05a2`), on the tests of pull requests 1
and 3. CI's run 41 at `1ee05a2` passed every row it runs: 202 rows and 290 unit tests. The 12
rows tagged `@gpu` and `@cuda-image` passed on homelab's Arc
([test/runs/2026-12-02-move-closing-run.md](test/runs/2026-12-02-move-closing-run.md)). It was
released as 0.10.0 at `db7d98f`, with BS-80 and BS-81 run at the release; BS-82 waits for drome's
pin ([test/runs/2026-12-02-release-0.10.0.md](test/runs/2026-12-02-release-0.10.0.md)).

**What it is now**

- **The server** offers `train`, `pretrain`, `answer`, `validate`, `view` and `cancel`, and
  serves `drome://tool.yaml` and the skill. It checks the arguments before it opens any file. The
  commands are `serve`, `pack`, `validate` and `probe`. `check`, `append`, `corpus` and the unit
  protocol are gone.
- **Files named by their paths** are answered with the run before they are read. The run then
  copies them itself, checks each path again, and opens it following no link. A call sent again
  is answered with its run before its paths are checked. A file under `out/` is a copy, never a
  link.
- **Training:** each answer of a chat is a sequence of its own, after its prompt (FS-67). A
  checkpoint records how many there are. Its key takes each artifact by its digest and size, and
  a file given by path as the artifact it was copied as. A list of artifacts may hold lists, one
  level deep. A chat template that cannot be compiled, and tensors whose shapes differ from
  `config.json`, are complaints about the weights, made before anything is trained.
- **How a call fails** is told by how its process ended. A cancel comes first. Then a kill by the
  kernel at the container's memory limit (`budget`). Then what the process itself reported.
  academia's own faults are `transient`.
- **`answer`** loads `model.gguf` once, in academia's completer (`complete.cpp`). The completer
  writes `ready` once the model is loaded, and exits 4 where no context could be made and 3 on
  any other failure. A context that cannot be made before the first answer is `capability`, on a
  GPU and the CPU alike.
- **Temporary files (FS-70, `temporary.py`).** Each academia has a random id, which is in its
  files' names. Each folder has a lock file taken with `flock`. Every process of a call holds the
  locks, and the write end of a pipe whose end of file shows that they have all ended. A server
  that starts removes only what has such a name and an id whose lock it can take. It follows no
  link and enters no mount point, which it tells by `mnt_id`. Scratch goes to the first of
  `ACADEMIA_WORK` and `/work` that qualifies. It goes to the temporary directory only where
  neither qualifies.
- **A cancel** stops the unpacking of the weights, the writing of the result and the copy to
  `out/`, each also within one large file, and leaves no partial file. The checkpoint is dropped
  only after that copy and a last look for a cancel.
- **`test_end`** (part 2's Terms): `server` takes `error` alone. `memory` is refused where the
  container has no limit. The completer's `--test-end` is hidden.
- **`build.py`** runs from this repository's root, with `--variant`, `--namespace`, `--tag`,
  `--archive` and `--no-import`, and never deletes the base image. Each build makes its layer in
  a folder of its own, and uses only a complete one. Both images are about 2.42 and 2.69 GiB in
  zstd layers. Their kept layers' Ubuntu and Intel packages are not pinned to a version, so a
  build from nothing may get newer ones.

**What the code decided, where the specs left room**

- **Arguments:** an empty list is answered before the device is checked. A whole number written
  `3.0` is accepted. A single artifact is refused where a list is expected.
- **Paths:** a path whose links change as it is opened is tried five times, then ends the run
  `capability`. An artifact that cannot be written under `--files` still completes the run, with
  no `path`, and standard error says why.
- **Training:** an answer whose layout adds no tokens counts as nothing. A GGUF that cannot be
  read back is `capability`. `gguf_type` takes llama.cpp's names, not numbers.
- **Templates:** one nested too deeply to compile (`RecursionError`) is the weights' fault, as a
  `SyntaxError` is, while nothing is being rendered.
- **Completer:** one that has stopped answering gets 10 s to end by itself before it is killed.
- **Scratch folders:** where a folder qualifies but neither can be used, the call ends
  `transient`, and `pack` fails, naming why for each folder.
- **Endpoints:** what academia has to say waits for the device line.
- **Processes that outlive their call:** one that outlives it by more than 2 s keeps its files
  and locks. They are looked at again as a later call starts or closes.
- **Stopping:** removing files at a server's end is given 1.5 s. By their limits, a server's
  waits add up to 3.9 s at an endpoint and 4.7 s for a started server, of the 5 s it has.

**Known limits**

- **A kernel kill just before academia's own kill** cannot be told from it.
- **`memory` ends a process with an error after it takes twice the limit**, where the Terms say
  it takes memory until the kernel kills it. This shows where swap would let it go on.
- **`pretrain` reads its text without looking for a cancel.**
- **Very large scratch files may be left for the next start**, since a server's end gives their
  removal 1.5 s. A large folder left by a process that outlived its call can delay the later call
  that removes it.
- **Where a folder has no working `flock`**, temporary files that used to be written there now
  fail, as FS-70 requires. Where the system gives no `mnt_id`, no folder is removed.
- **A cleanup on NFS** was not tested. A folder that several hosts share over a network is not
  supported.
- **FS-39's GGUF check** covers the four per-layer keys that llama.cpp requires on every
  architecture, and no other.
- **llama.cpp's SYCL build** finds no Level Zero loader or headers, and builds without its Level
  Zero support. What that costs in speed was not measured.
- **The CUDA image has not computed on an NVIDIA GPU.** No scenario asks it to.

### Batch `train-skill`, closed 2026-12-18

Part 1's FS-72 and BS-110, on `specs-v7`: the skill `drome-train-model` carries what the first
run of drome's tutorial 4 had to guess, in the text its second run passed with. The tests are
pull request 5 (`0d3159a`), the feature file alone, since the steps were there. No code was
written: the build copies `specs/drome` into the image, so an image built from `specs-v7`
serves the new skill, and BS-110 failed only against the tree of `academia-v0.10.0`. Pull
request 6 (`1519069`) changes the version to 0.10.1, the owner's, for the release that carries
the skill. CI's run 55 at `1519069` passed every row it runs: 203 rows and 290 unit tests. The
12 rows tagged `@gpu` and `@cuda-image` were not run again, since nothing they test changed.
The release 0.10.1 and drome's pin follow the close.
