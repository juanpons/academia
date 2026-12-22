# academia — functional specs

**Status: approved by the owner, 2026-11-29, as `specs-v1` ("Approve, raise limit"). Approved
by the owner, 2026-11-29, as `specs-v2` ("Approve both"), from the first test session's
questions: FS-1, FS-48, FS-51, FS-54, FS-55 and "The build's record". Approved by the owner,
2026-11-29, as `specs-v3` ("Approve specs-v3"): the skill alone, as FS-13 requires it, and as
drome's `install` takes it. Approved by the owner, 2026-11-29, as `specs-v4` ("Approve
specs-v4"), from the review of the first tests: FS-47. Approved by the owner,
2026-12-01, as `specs-v5` ("Approve specs-v5"), from the review of the first build, its 14
questions decided by the owner the same day: FS-3 to FS-5, FS-7 to FS-9, FS-16 to FS-20, FS-25, FS-34 to FS-37, FS-39, FS-42 to
FS-44 and FS-46 change, with FS-31's words for its checkpoint's key, and FS-66 to FS-71 are
new. Approved by the owner, 2026-12-01, as `specs-v6` ("Refuse both"): what `test_end` is refused,
in part 2's Terms, and no requirement. Approved by the owner, 2026-12-18, as `specs-v7`
("Approve specs-v7"), from the two runs of drome's tutorial 4: the skill's text, and FS-72 new.** What academia must do, one
requirement at a time. [DESIGN.md](/DESIGN.md) says why; this file says what passes. The
scenarios are in [BEHAVIOUR-SPECS.md](BEHAVIOUR-SPECS.md).

## How a requirement is written

Each requirement has a number, `FS-n`, that is never reused, a statement in the present tense, a
**Verify** line saying what is done and what passes it, and the **Scenarios** that run it. A
requirement belongs to one part ([METHOD.md](/METHOD.md), "The parts").

"TOOLS.md" is drome's tool specification, `specs/TOOLS.md` in drome's repository; its rules are
cited by number, T-1 to T-17, and not repeated here. A requirement carried over from drome's
specs, where academia was specified until its version 0.9.1, names the requirement it comes
from, as "(drome's FS-n)"; drome's batch that pins academia retires those from drome's specs.
"(new)" marks one that drome's specs never held.

## Terms

- **The image**: academia's Arc image under test, `academia:<version>`; **the CUDA image** is
  `academia:<version>-cuda`.
- **A server**: `academia serve --http 127.0.0.1:0 --state <s> --files <f>` started from the
  image, `<s>` and `<f>` fresh folders, with no GPU given unless the scenario says so.
- **A started server**: the image run as TOOLS.md's started tool (T-13): `academia serve` on its
  standard input and output, with `/artifacts`, `/out` and `/state` mounted and
  `/run/tool/resources.json` written.
- **The client**: the test, an MCP client of the revision 2026-07-28 that declares tasks, unless
  the scenario says it declares none or speaks 2025-06-18.
- **The tiny model**: `test/fixtures/tiny-llama`, a Llama of 2 layers and hidden size 64 with a
  byte-level BPE tokenizer; **the tiny weights**: the tiny model made a weights artifact by
  `academia pack`.
- **A run**: one call of `train`, `pretrain` or `answer`, from its start to its end, whether a
  task or answered by its key.

## Starting academia, with no drome

What a test reads to reach academia. Written before the first test session, so that no step has
to guess it.

- **The image** is named by the environment variable `ACADEMIA_IMAGE`, a reference containerd
  holds, with `ACADEMIA_NAMESPACE` its namespace (`academia-ci` when not set). The CUDA image is
  `ACADEMIA_CUDA_IMAGE`; a scenario that needs it and finds none fails saying so.
- **The build's record** is what `tools/build_image.sh <namespace> <tag> <folder>` writes to
  `<folder>` as it builds the image: `drome-before.txt`, what `ctr -n drome images ls` printed
  before the build, and `build.log`, what `build.py` wrote to its standard output. CI and the
  role sessions build the image under test with it. `ACADEMIA_BUILD_RECORD` names the folder; a
  scenario that needs the record and finds none fails saying so. A test may list the images of
  the namespace `drome`, and changes nothing there.
- **`academia serve --http <host>:<port>`**, the port 0 letting the system choose, writes to
  standard error, once it answers requests, a line beginning `academia serve: MCP at
  http://<host>:<port>/mcp` with the port in use, and ends within 5 seconds of SIGTERM. A test runs it in a container of the image with the
  host's network, and reads that line.
- **A started server** writes nothing but MCP's messages to its standard output (T-13), and ends
  when its standard input closes.
- **Commands** (`academia pack`, `academia validate`, `academia probe`, `academia --version`) are
  run in a container of the image, with the folders they read and write mounted.

## Part 1 — The server

`academia serve` as a tool server: what it lists, how a long run is followed with no tasks, how
artifacts reach it, what it refuses, and what it serves for drome. What each tool does is in
parts 2 and 3.

#### FS-1 — `academia serve` is a tool server that keeps the tool specification

`academia serve` is an MCP server on its standard input and output, and with `--http <address>`
at that address under `/mcp`; `drome tool check` passes every rule of TOOLS.md from T-1 to T-16
that it reaches, against a server and against a started server (drome's FS-803).

- **Verify:** run `drome tool check` against a server three times: plainly; with `--call
  validate`, the kind `corpus` and `--artifact file`; and with `--call pretrain`, for 4,000
  steps on a text named by its path in the server's folder, with no `--artifact`. Then run
  `drome tool check --image <the image> --namespace <its namespace> -- academia serve`. Passes
  if no run writes `fail`; the first writes `pass` for T-1 to T-4 and T-14 to T-16, the second
  for T-5, T-7, T-11 and T-12, the third for T-6 and T-8 to T-10, and the last for T-13; fails
  otherwise. `validate` ends in the call (FS-47), so it has no task for T-6 and T-8 to T-10;
  and the check's own artifact is random bytes, which `pretrain` refuses at once (FS-30), so a
  real text keeps its run working until the check cancels it. Corrected for `specs-v2`, from
  the first test session.
- **Scenarios:** BS-1

#### FS-2 — It lists academia's six tools, each with its arguments

`tools/list` lists `train`, `pretrain`, `answer`, `validate`, `view` and `cancel`, and no
other. Each tool's `inputSchema` names its arguments: a tool's options under their names, with
`_` for `-` and each option's default, and its inputs as artifacts, which parts 2 and 3 name
(drome's FS-804; `answer` and `validate` new, `corpus` gone).

- **Verify:** list the tools of a server. Passes if the names are exactly those six; `train`'s
  schema requires `model` and `examples` and gives `rank` the default 16 and `max_seq_len`
  2048; `pretrain`'s requires `text` and one of `steps` and `tokens`; `answer`'s requires
  `weights` and `cases`; `validate`'s requires `file` and `kind`; and `view`'s and `cancel`'s
  require `run`; fails otherwise.
- **Scenarios:** BS-2

#### FS-3 — Arguments a tool does not take are refused at the call, and start no run

A call with an argument the tool's `inputSchema` does not name, or with a value of another type
than it gives, is answered an error result, whether or not the call declares tasks and in either
revision: `isError` `true`, `drome/class` `underspecified` in its `_meta`, the text naming the
argument and, for one not named, the arguments the tool takes. No run and no task is started,
and the result holds no `run` (drome's FS-867).

Where an argument takes a list of artifacts, `train`'s `examples` and `pretrain`'s `text`, each
entry is one artifact or one list of artifacts that is not empty, and the entries are read in
order as one list. The `inputSchema` says so. A list within such a list, and an empty list
within the argument's, are refused as above, the text naming the argument. An empty `text` is
FS-29's, and an empty `examples` is answered an error result of the class `capability`, its
reason holding `no training examples`. `pretrain` reads each distinct item once, in the order of
their digests, however they are listed. A client that puts a Dataset's items among others sends a list
within the list.

- **Verify:** call `pretrain` with `max_seq_len` 64 from a client of the older revision; call
  `train` with `steps` `"many"` from a client with no tasks; and call `answer` with `model`
  declaring tasks. Passes if each answer is a complete result with `isError` `true` and the
  class `underspecified`, the first naming `max_seq_len` and `seq_len`, the second `steps`, the
  third `model` and `weights`; none holds a `run` or is a task; and no training or answering
  process was started; and if the same holds of `train` with a list within a list of its
  `examples`, naming `examples`, and of `pretrain` with an empty list within its `text`, naming
  `text`; and if `train` with its 8 examples as one list of 3 and 5 single ones reads the same 8
  in the same order as it does given one list of them, which the `inputSchema` of `train`
  accepts while it refuses the two refused calls' lists; and if `train` with an empty `examples`
  is an error of the class `capability` whose reason holds `no training examples`, and
  `pretrain` given the same items in two orders, once with one item twice and within a list,
  gives the same `items`; fails otherwise. The lists decided by the owner, 2026-12-01.
- **Scenarios:** BS-3, BS-83, BS-108

#### FS-4 — A long run for a client with no tasks is answered with its key

A call of `train`, `pretrain` or `answer` that declares no tasks, in either revision, is answered
at once with a complete result whose `structuredContent` is `{"run", "state", "status"}`: the
run's key, `working`, and the run's status message; the run goes on in the server as a task's
does (drome's FS-859). The answer does not wait for a file named by its path, however large
(FS-71).

- **Verify:** call `train` on the tiny model for 40 steps, declaring no tasks, once in each
  revision. Passes if each call is answered within 10 s with a complete result holding a `run`,
  `state` `working` and a `status`, no error, and the run is still working after the answer;
  fails otherwise. With files named by their paths: FS-71's Verify.
- **Scenarios:** BS-4, BS-84

#### FS-5 — `view` reads a run by its key

`view` takes `run` and answers a complete result whose `structuredContent` holds `run` and
`state`: while the run works, `working` with its `status`; once it has ended well, `completed`
with `result`, the `structuredContent` the call would have been answered with; `failed` with
`error`, the failure's message and its class, which is never null; or `cancelled`. Of a
complaint, the class is `upstream`, and `error` holds it too, as `complaint`. A key the server does not keep is
answered as an error naming it. A run is kept for `view` as long as its task would be (drome's
FS-860).

- **Verify:** the run of FS-4's first call; `view` it at once, and again after it has ended;
  `view` a run of `train`, declaring no tasks, one of whose examples is no chat example; and
  `view` the key `no-such`. Passes if the first answers `working` with a `status` naming a
  step; the second `completed`, its `result` naming the weights artifact; the third `failed`
  with an `error` holding a message, the class `upstream` and the `complaint` about that
  example's artifact; and the last is an error result naming
  `no-such`; fails otherwise. The class of a failure of academia's own: FS-66's Verify.
- **Scenarios:** BS-5, BS-88

#### FS-6 — `cancel` stops a run by its key, and the log says so

`cancel` takes `run`, stops that run as `tasks/cancel` stops a task (T-9), and answers `{"run",
"state": "cancelled"}`; `view` then answers `cancelled`. For a run that has ended it changes
nothing and answers the run's state; a key not kept is an error naming it. A run stopped by
`cancel` or by `tasks/cancel` is written to the server's standard error as `cancelled` with its
key, and with no class of failure (drome's FS-861, FS-868).

- **Verify:** a run of `train` for 4000 steps answered with its key, working; `cancel` it;
  `view` it; `cancel` it again; and `cancel` a run that completed. Passes if the first answers
  `cancelled` and the training process has ended within 10 s, `view` answers `cancelled`, the
  second `cancel` answers `cancelled`, that of the completed run answers `completed`, its result
  still read by `view`; and of the lines the server wrote to its standard error after the first
  `cancel`, one holds `cancelled` and the run's key and none holds `transient`; fails otherwise.
- **Scenarios:** BS-6

#### FS-7 — The same call while its run works starts no second run

A call of `train`, `pretrain` or `answer` that declares no tasks and carries no idempotency key,
whose arguments equal those of a run of that tool still working that was started so, is
answered with that run's key and state, and starts nothing. Once that run has ended, the same
call starts a new run. With an idempotency key, T-8 says the same (drome's FS-862). The
arguments are compared as they were sent: a file named by its path, by that path alone, so that
the same call after the file was changed is still the working run's.

- **Verify:** call `train` declaring no tasks; send the same call again while the run works;
  cancel the run; send the same call a third time. Passes if the second answer holds the first
  run's key, one training process ran, and the third answer holds another key; fails otherwise.
  With a file that is changed meanwhile: FS-71's Verify. By the path alone, decided by the owner,
  2026-12-01.
- **Scenarios:** BS-7, BS-85

#### FS-8 — At an endpoint, a file under `--files` stands for an artifact

`academia serve --http` takes `--files <directory>`. Where a tool's argument takes an artifact,
it then also takes `{"path": "<p>"}`, `<p>` a path relative to that folder, and reads that
file. Each artifact a result names is then also written under the folder, as `out/<hex>`, the
result naming it there as `path` beside `artifact` and `bytes`, and the result's text naming
the `path` too. The artifact routes (T-12) answer as before. Each tool's description says so
(drome's FS-863, FS-866).

That file is a copy of the artifact and no link to it: to change it changes no artifact. Where a
later result names the same artifact, and the file is not there, is a link of either kind, a hard link to any other name among
them, or does not hold the artifact's bytes, it is written again as a file of its own, since `out/<hex>` names those bytes. Where it cannot be written, the
result names the artifact with no `path`, and the server's standard error names the file and
says why.

- **Verify:** a server; call `validate` with `kind: corpus` and `file` as a path to a corpus
  file in its folder; train the tiny model for 4 steps with the model and the examples as
  paths, declaring no tasks, and `view` the run once it has ended. Passes if the first is
  answered as the same file sent as an artifact is; the `view`'s result names the weights with a
  `path` under `out/` whose file's SHA-256 is the artifact's digest, its text holds that `path`,
  and `GET` of that artifact answers the same bytes; and if, once one byte of that file is
  changed in place, `GET` of the artifact still answers the bytes it did, the same run made again until it names the same artifact and `path`, 5 times at most, leaves
  there a file that holds the artifact's bytes; the same once that file is replaced with a hard
  link to the server's own file of the artifact, under `<s>/artifacts/`, the two then being
  separate files (where none of the 5 runs makes the same artifact, nothing is shown and the
  scenario fails saying so); and, on a server whose
  folder has a file named `out` in place of that folder, a run ends well, its weights named with
  no `path` and the server's standard error naming `out`; fails otherwise. The copy decided by
  the owner, 2026-12-01, in place of hard links.
- **Scenarios:** BS-8, BS-87

#### FS-9 — A path outside the folder, or with no folder, is refused

A `{"path"}` argument is answered at the call as an error result of the class `underspecified`
naming the path, nothing is read, and no run or task is started: where the server was started
with no `--files`, the error naming `--files`; where the path is absolute; where it resolves, its
symbolic links followed, outside the folder; and where it names no file. `--files` without
`--http` is refused at the server's start (drome's FS-864). What is wrong with a file only when
it is read is FS-71's.

- **Verify:** `academia serve --http` with no `--files`, called with a path; a server called
  with `/etc/hostname`, with `../x`, with `link/x`, `link` being a symbolic link in its
  folder to a folder outside it, and with `no-such.txt`; and `academia serve --files <d>` with no
  `--http`. Then the same five calls of `train`, the path in its `examples`, its `model` good weights, and
  `pretrain` and `answer` each with `no-such.txt`, all declaring tasks. Passes if each call is a
  complete result, no task and with no `run`, an error of the class `underspecified`, that of the
  server with no `--files` naming `--files` and the others their path, no file outside the folder was opened, and the last exits
  with a status that is not 0, naming `--http`; fails otherwise.
- **Scenarios:** BS-9, BS-10, BS-109

#### FS-10 — A client of the older revision is answered as one of the modern

A client that opens a server with `initialize` at 2025-06-18 is answered that version, lists
the tools and calls them, each call answered as the same call of the modern revision that
declares no tasks is (drome's FS-858, academia's half).

- **Verify:** from a client of 2025-06-18, initialize, list the tools, call `validate` with a
  chat file of one good example, and call `train` for 40 steps. Passes if the initialize is
  answered `2025-06-18`, the list is FS-2's, `validate` answers `pass`, and `train` is answered
  as FS-4 says; fails otherwise.
- **Scenarios:** BS-11

#### FS-11 — academia serves its template for drome

The server declares MCP's `resources` capability, and `resources/list` lists the resource
`drome://tool.yaml` of type `application/yaml`, whose read answers one text whose bytes are
those of [`specs/drome/tool.yaml`](drome/tool.yaml) at the commit the image was built from:
academia's template, the `Tool` manifest of TOOLS.md's T-15, named `academia`, listing the six
tools of FS-2 as its calls, each of class `reads` (new).

- **Verify:** list a server's resources and read `drome://tool.yaml`; compare the text with the
  file; parse it. Passes if the list holds the resource with that type, the text is byte for
  byte the file's, and its `spec.calls` are exactly FS-2's six, each `class: reads`; fails
  otherwise. `drome tool check` judges the template itself (FS-1, T-15).
- **Scenarios:** BS-12

#### FS-12 — academia serves the skill `drome-train-model`

`resources/list` lists `skill://drome-train-model/SKILL.md` of type `text/markdown`, and
`resources/read` of it answers one text whose bytes are those of
[`specs/drome/skills/drome-train-model/SKILL.md`](drome/skills/drome-train-model/SKILL.md) at
the commit the image was built from; each other file of that folder is listed under
`skill://drome-train-model/` and read the same way; and no resource is listed but these and
FS-11's (drome's FS-813, the skill moved here; new as a resource).

- **Verify:** list a server's resources, and read each under `skill://`. Passes if the list is
  FS-11's resource and one for each file of the skill's folder, with `SKILL.md` of type
  `text/markdown`, and each text is byte for byte its file's; fails otherwise. `drome tool
  check` judges the skill's frontmatter (FS-1, T-16).
- **Scenarios:** BS-13

#### FS-13 — The skill trains through academia's calls, and names nothing that left

The skill `drome-train-model` tells a session that a drome trains by calling academia's tools
`train` and `pretrain` through a Tool `academia` installed from academia's template; that held-
out cases are judged by a Check whose `call` names `academia.answer`, with a judge, and a
training file by one whose `call` names `academia.validate`; and that data is added to a
Dataset by a node that `executes: append`. It names no `academia check`, `academia append`
nor `academia corpus`, and no call `academia.corpus` (drome's FS-813, rewritten for the calls).

- **Verify:** read the skill's files as FS-12 serves them. Passes if a line holds
  `academia.answer` and `call`, a line holds `academia.validate`, a line holds `executes:
  append`, a line holds `academia.train`; and no file holds `academia check`, `academia
  append`, `academia corpus` or `academia.corpus`; fails otherwise.
- **Scenarios:** BS-14

#### FS-72 — The skill gives a session what a first training needs

The skill `drome-train-model` gives, in its own text, what a session cannot find out from drome:
that a judge program reads the cases with `drome-input list` and `drome-input read`, since they
are in no file, and writes `/run/drome/results.jsonl`, with a program that does so; the node of
the dry run, which reads the Model's weights and ends with `drome-output answer`; the node that
registers the new version, which reads its attempt first and otherwise calls `drome_register`
with `drome-call`; that a Model which is only trained and judged needs no `endpoint` and no
server; that the session cannot read a Dataset's items, so it asks the owner for what the
import printed and confirms the digest with `artifact`; that the question offering a version
waits one hour unless the policy's `questions` says otherwise, with a day proposed,
`deadlineSeconds: 86400`; that the owner may give their answer ahead, with its condition; and
what a session does when the question expired. It no longer says that the base's version
carries the `endpoint` that serves the same model (new).

- **Verify:** read the skill's files as FS-12 serves them. Passes if a line holds `drome-input
  list`, a line holds `drome-input read`, a line holds `/run/drome/results.jsonl`, a line holds
  `drome-output answer`, a line holds `drome-call` and `drome_register`, a line holds ``needs
  no `endpoint` ``, a line holds ``confirm the digest with `artifact` ``, a line holds
  `deadlineSeconds: 86400`, a line holds `answer ahead`, a line holds `question expired`; and
  no file holds `so both versions can be compared`; fails otherwise. Decided by the owner,
  2026-12-18, from the two runs of drome's tutorial 4: the first, with the skill of
  `specs-v5`, failed at each of these points; the second, with this text, passed each at its
  first attempt.
- **Scenarios:** BS-110

#### FS-71 — A run copies the files it is given by path

A call of `train`, `pretrain` or `answer` that names files by their paths is answered as FS-4 and
FS-42 say before any of them is read: the run copies each among the server's artifacts, where
it reads it, so what a file holds when it is copied is what the run reads. Each path is checked
again as FS-9 says as its file is copied. A path that then leads outside the folder ends the run
with an error of the class `underspecified`; a file that cannot be read, or is gone, with
`capability`; and one whose copy cannot be kept among the server's artifacts with `transient`.
Each error names the path. `validate`, which is no run, reads its file in the call, with the same
classes. `test_copy_after` <n>, taken by the three tools and not listed, has the run wait n
seconds before it copies.

- **Verify:** on a server, call `train`, `pretrain` and `answer`, each with its inputs as paths
  and `test_copy_after` 40, declaring tasks, and again declaring none. Passes if each is
  answered, within 5 s, a task or a run's key, with the run working. Call `train` with the model
  and one JSON Lines file of 8 examples as paths, 4 steps and `test_copy_after` 10, declaring no
  tasks; replace that file with one of 9 examples; and send the same call while the first run
  works. Passes if both answers hold one key, and the run's `academia.json` gives
  `exampleCount` 9. And call `train` with `test_copy_after` 5 and its examples as the path
  `late.jsonl`, the file meanwhile deleted, or replaced by a link to one outside the folder; and
  with a file of 100 MiB on a server whose `--state` is a filesystem of 64 MiB. Passes if each
  call is answered a task, the runs end with errors of the classes `capability`,
  `underspecified` and `transient` in turn, each naming `late.jsonl`, and no file outside the
  folder was opened; fails otherwise. Decided by the owner, 2026-12-01: a large file made a call
  wait past FS-4's and FS-42's times. (new)
- **Scenarios:** BS-84, BS-85, BS-86

### Decided in part 1

- **`specs-v7`, decided by the owner, 2026-12-18:** the skill carries what the first run of
  drome's tutorial 4 had to guess (FS-72): how a judge program reaches the cases, the dry run's
  node, the register node's program, that a Model trained and judged needs no server, how the
  session gets the packed model's digest, and the question's deadline, an answer given ahead
  and an expired question. The skill's text is the one the second run passed with.

- **`specs-v5`, decided by the owner, 2026-12-01:** files named by their paths are copied inside
  the run and compared by path (FS-7, FS-71); one level of lists within a list (FS-3); copies
  under `out/` (FS-8). Settled at its writing, for the owner's approval with the rest: an edited
  file under `out/` is written again when a result names its artifact (FS-8), so that a file's name and bytes agree; an edit to keep goes under another name; `pretrain`
  goes on reading each distinct item once, in the order of their digests (FS-3); and the class
  and `complaint` that `view` gives of a complaint, and the class of an empty `examples`, are
  written down as built (FS-5, FS-3).

- **Six tools, one Tool.** drome installs academia as one Tool of six calls, from its template;
  each call `reads`, since academia publishes nothing outside itself and a run's effects end
  with its cancel. drome's examples had one Tool per tool (drome's area 10.8); with calls
  (drome's section 11), one is enough, and the owner's installing drome sets each call's
  resources.
- **The skill's files are this repository's**, under `specs/drome/skills/`, judged as specs are:
  the coder serves them and never writes them.

## Part 2 — Training

What `train` and `pretrain` do, and `academia pack`: the weights artifact each makes, how a run
reads its inputs and refuses what it cannot read, the device it trains on, its checkpoint, the
limits that end a run with a reason, and the GGUF it writes. How a run is called, followed and
cancelled is part 1's; how trained weights are judged is part 3's.

Terms added here:

- **Weights artifact**: a tar holding a model in two forms, its Hugging Face files under `hf/`
  and a GGUF file `model.gguf`, with `academia.json` saying how it was made.
- **Training example**: a JSON object `{"messages": [...]}`, each message `{"role",
  "content"}` with a non-empty string `content` and `role` one of `system`, `user` and
  `assistant`, the last an `assistant`, and at least one of them from `user`. Its messages are
  counted from 0.
- **An answer of an example**: one of its `assistant` messages that has a `user` message before
  it. So an example has at least one.
- **A sequence**: an answer of an example together with its prompt (FS-67), which one step
  trains on.
- **Text item**: an artifact that is non-empty UTF-8 text.
- **A complaint**: an error result whose `_meta` holds `drome/complaint`, an object with the
  `artifact` it is about, as `sha256:<hex>`, and the `reason`; it carries no `drome/class`.

Digests in `academia.json` (`base`, `examples`, `items`) are 64 hexadecimal digits, with no
`sha256:`. An argument whose name begins `test_` is taken by a tool and not listed in its
`inputSchema`; "Decided in part 2" names them. One of them, `test_end`, `<where>:<how>`, taken
by `train`, `pretrain`, `answer` and `validate`, makes a part of the call really end, so that
what follows is academia's own handling of it:

- `<where>` is `server`, the call's own work in the server's process; `training`, the training
  process, before its first step; `converter` or `quantizer`, the process that converts the
  model to GGUF or quantizes it; and, for `answer`, `layout`, the process that lays the cases
  out, and the completer: `completer-loading`, while it loads the model; `completer-context`,
  as it makes the model's context, before the first answer; and `completer-answer`, after its
  first answer.
- `<how>` is `error`, an error that nothing handles, or, in a program that is not Python, an end
  with a status that is not 0 (in `completer-context`, the end it makes when it can make no context; `quantizer` is
  academia's own process started in place of `llama-quantize`, whose end is handled as that
  program's); `killed`, SIGKILL; or `memory`: it takes memory until the kernel kills it, having
  first raised its own `oom_score_adj` to 1000, so that the kernel picks it and not the server.

A call given `server` with any `<how>` but `error`, or `memory` where the container has no memory
limit, is refused, as FS-3 refuses, with the text naming `test_end`, and no run or process is
started.

#### FS-14 — `academia pack` makes a weights artifact from a model's files

Given a directory of a Hugging Face model, `academia pack HF_DIR OUT [--gguf-type T]` writes to
`OUT` a weights artifact: that model's files under `hf/`, the same model converted to GGUF as
`model.gguf`, and `academia.json`, which gives `{"academia": <version>, "made": "pack", "base":
null, "ggufType": <T, in lower case>}`, `T` being `q8_0` where not given; and exits 0.

- **Verify:** pack the tiny model, once with no `--gguf-type` and once with `--gguf-type F16`.
  Passes if each exits 0, its tar holds `hf/config.json`, `hf/model.safetensors`,
  `hf/tokenizer.json`, `model.gguf` and `academia.json` with exactly those four fields, the
  version that of `academia --version`, `ggufType` `q8_0` and then `f16`, and the image's
  llama.cpp loads each `model.gguf` and completes 1 token; fails otherwise (drome's FS-550).
- **Scenarios:** BS-15

#### FS-15 — `academia pack` refuses a model it cannot pack

`academia pack` exits with status 1, naming what is missing, and writes no file at `OUT`, when
`HF_DIR` has no `config.json`, when it has no `*.safetensors`, and when its tokenizer has no chat
template: `train` lays every example out with the base's template (FS-19), and `answer` puts
every case to the model with it.

- **Verify:** pack the tiny model's files three times, each with one of `config.json`,
  `model.safetensors` and the chat template removed. Passes if each exits 1, its standard error
  naming `config.json`, `safetensors` and `chat template` in turn, and no file exists at `OUT`;
  fails otherwise (drome's FS-558; the first two new).
- **Scenarios:** BS-16

#### FS-16 — `train` answers the model it trained

A call of `train` given `model`, one weights artifact, and `examples`, a list of artifacts of
training examples, trains a LoRA adapter on those examples, merges it into the base, and answers
a result whose `structuredContent` names the new weights artifact at `weights` and holds its
`academia.json` at `academia`. That `academia.json` gives `made` `train`; `base`, the base
artifact's digest; `examples`, the digest of every artifact of examples; `exampleCount`, the
examples read; `sequenceCount`, their sequences (FS-67); `lora`, the `rank`, `alpha` (twice
the rank where not given) and `targets`; `lr`,
`epochs`, `seed` and `steps`; `resumedFrom` and `checkpointDiscarded` (FS-25); `loss`, the
training loss at the `first` and the `last` step; `device` and `precision`; `ggufType`, the
base's unless the call gives `gguf_type`; `ggufLayers` (FS-38); and `cacheFreed` (FS-33). Its
`hf/` holds the merged model and no adapter file.

- **Verify:** on a server, call `train` with the tiny weights and 8 training examples for 20
  steps, rank 8, seed 7, a learning rate of 0.01 and the device `cpu` (the fine-tune), once with
  no `gguf_type` and once with `gguf_type` `f16`. Passes if each result names a weights artifact whose
  `academia.json` equals the result's `academia` and holds each of those fields with the values
  the call gave, `alpha` 16, `exampleCount` 8, `sequenceCount` 8, `steps` 20, `device` `cpu`, `ggufType` the tiny
  weights' (`q8_0`) and then `f16`, and a last loss below its first; whose `hf/` holds no
  `adapter_config.json` or `adapter_model.safetensors`, and a `model.safetensors` that differs
  from the tiny weights'; and whose `model.gguf` the image's llama.cpp loads and completes 1
  token with; fails otherwise (drome's FS-551, FS-805).
- **Scenarios:** BS-17, BS-100

#### FS-17 — An input `train` cannot read is complained of, before any step

`train` reads its whole input before its first step, and before it loads the model. The call is
answered a complaint about an artifact, its reason saying why, with no step trained and no
checkpoint written:

- about `model`, before any example is laid out, when it is not a weights artifact, or when it
  has no chat template, or one that is no template, such as one that does not parse, the reason
  holding `chat template`;
- about an artifact of `examples`, when it is not a training example; when the base's chat
  template refuses to lay one of its sequences out; when an answer's layout does not begin with its
  prompt, or has nothing after it (FS-67); or when a sequence is longer than `max_seq_len` tokens. For all but the
  first the reason names the answer, as `message <i>`, and for one too long its tokens and the
  limit.

A sequence too long is not cut, nor left out: cut, it would teach a reply that stops halfway,
and left out, its answer would silently teach nothing.

- **Verify:** on a started server with an empty `/state`, call `train` for 20 steps with a
  checkpoint every 5, a `max_seq_len` of 512 and the device `cpu`, in turn: with 8 training
  examples and one more whose last message is from `user`; with 8 and one that holds no message
  from `user`; with 8 and one whose one sequence is of 600 tokens; and with a text item as
  `model`. Passes if each answer is a complaint naming the odd artifact's digest, its reason
  holding `user`, then `user`, then `600` and `512`, then `weights artifact`; no status of the
  run names a step; nothing is written under `/out`; and `/state` is empty. And on a server:
  with the tiny weights with their chat template taken out, and with one that does not parse,
  given good examples, a complaint naming the weights' digest, its reason holding `chat
  template`; with the tiny model packed, its `hf/config.json` then given twice its `hidden_size`, so that it
  cannot be loaded, and with one example, a complaint naming the weights' digest; with the same
  weights and, in turn, a template whose answer does not begin with its prompt, one that writes
  no `assistant` message and no heading for one, and one that raises on a system message, the
  last given an example of a system message, a user message and an answer, a complaint naming
  the example's digest and `message 1`, `message 1` and `message 2`, so made before the model is
  loaded; and with one line of JSON Lines whose second answer's
  sequence alone is too long, one naming the line, `message 3`, its tokens and the limit; fails
  otherwise (drome's FS-552, drome's FS-811; the `model` case new). The template's complaint
  decided by the owner, 2026-12-01, for `answer` too (FS-43): a template that is missing or
  broken is the weights' fault.
- **Scenarios:** BS-18, BS-20, BS-98, BS-101, BS-103

#### FS-18 — An artifact of JSON Lines holds one example per line

An artifact of `examples` that parses as one JSON document is one example. One that does not is
read as JSON Lines, one training example per line, blank lines skipped; a complaint about one of
its lines names the artifact and, in its reason, the line's number. `exampleCount` counts the
examples read across every artifact, and `sequenceCount` their sequences; `epochs`, where
`steps` is given, is the steps over `sequenceCount`, and where `epochs` is given and `steps` is
not, the steps are `epochs` times `sequenceCount`.

- **Verify:** on a server, call `train` for 20 steps on the device `cpu` with one artifact of 8
  training examples, one per line; and again with that artifact's line 3 ending with a `user`
  message. Passes if the first names a weights artifact whose `academia.json` gives `examples`
  as that one artifact's digest, `exampleCount` 8 and `epochs` 2.5, and the second is a
  complaint naming the artifact's digest, its reason holding `line 3`, with no weights; fails
  otherwise (drome's FS-574). Where examples have several answers: FS-67's Verify.
- **Scenarios:** BS-19, BS-20, BS-100

#### FS-19 — `train` lays a chat out with thinking off

`train` lays out every prompt and every answer through the base's chat template with thinking
switched off (`enable_thinking` false), which a template that has no thinking ignores, as
`answer` lays a case out (FS-41). The loss counts only what follows the prompt (FS-67). A trained model then
answers with no reasoning before its answer.

- **Verify:** the tiny model packed with a chat template that opens an answer with `<think>`
  unless `enable_thinking` is false; on a server, call `train` with `trial` 1 on one training
  example of one answer and the device `cpu`. Passes if the report's one step has as many
  tokens as Transformers gives the example's prompt and what follows it (FS-67), each on its own, from the
  same tokenizer and template, with `enable_thinking` false, and fewer than with it true; fails
  otherwise (drome's FS-564, its `train` half; the Verify new, in place of academia's own unit
  test). With several answers: FS-67's Verify.
- **Scenarios:** BS-21, BS-99

#### FS-20 — `train` lays an example out as its template allows

`train` asks the base's chat template for no layout of messages that hold none from `user`,
since a template may require one: a system message is laid out with the first user message after
it, never alone, and an `assistant` message before the first user message is laid out only in
the prompts of later answers (FS-67).

- **Verify:** the tiny model packed with a chat template that raises when a conversation has no
  user message; on a server, call `train` on it for 2 steps on the device `cpu`, with training
  examples each beginning with a system message; and with examples each beginning with an
  assistant message. Passes if each result names a weights artifact; fails if either is an error
  or a complaint (drome's FS-566; the assistant message new).
- **Scenarios:** BS-22, BS-102

#### FS-67 — Each answer of an example is trained as a sequence of its own

`train` makes one sequence of each answer of each example: its **prompt**, which is what the
base's chat template makes of the messages before the answer, asked for an answer with thinking
off, as `answer` makes of a case (FS-41); and what follows that prompt in the template's layout
of the messages up to and including the answer, with none after it and no request for another:
the answer's text and the end of its turn. The prompt and what follows it are made into tokens
each on its own, by the base's own tokenizer, with no special token added beyond those in the
text. The loss
counts every token after the prompt, and none of it. An `assistant` message with no `user`
message before it, such as a greeting, is in the prompts of the answers after it and is learnt
in none.

A step trains one sequence, and an epoch trains each sequence once, in an order drawn from
`seed`; a run's steps, and a step's tokens, are those of its sequences wherever they are named
(FS-18, FS-24, FS-34 to FS-37). Each answer is so learnt after exactly the prompt it would be
given, also where a template writes an earlier answer otherwise once more messages follow it, as
Qwen's do with an empty thinking block. A chat's earlier turns are trained again as the prompt
of each later answer, so its tokens grow faster than its answers.

- **Verify:** `turns`, the tiny model packed with a chat template that writes an empty thinking
  block before each answer after the last user message, as it does where it is asked for an
  answer with thinking off, and leaves it out before every earlier answer. On a server, with the
  device `cpu`, call `train` on it with `trial` 5 and one example of a system message and three
  turns of a user message and an answer, each longer than the last. Passes if the report has 3
  steps, longest first, whose `tokens` and `learnt` are, for the third, the second and the first
  answer, those Transformers gives, from the same tokenizer and template with thinking off, the
  prompt and what follows it, each on its own, and what follows it alone. Then call it on two
  examples, of three answers and of one, for 2 epochs, and again for 10 steps. Passes if the
  first's `academia.json` gives `exampleCount` 2, `sequenceCount` 4 and 8 steps, and the
  second's `epochs` 2.5. And call it with the strict template of FS-20, `trial` 5 and one
  example that begins with an assistant message, then a user message and an answer. Passes if
  the report has one step, whose `learnt` is what follows that answer's prompt, and the
  prompt's tokens count the greeting; fails otherwise. Decided by the owner, 2026-12-01 ("b",
  and its four details, "Take all four"): until then an example was laid out once, which failed
  with every example of two user turns where the template writes an earlier answer otherwise.
  (new)
- **Scenarios:** BS-99, BS-100, BS-101, BS-102

#### FS-21 — academia keeps its scratch files where there is room for them

`train` and `pretrain` unpack a weights artifact and write what they make — the unpacked base,
the merged model, its GGUF, the checkpoint's files — under the folder the environment variable
`ACADEMIA_WORK` names, where it is set; else under `/work` where it is a writable folder; and
under the temporary directory only where neither is. A run so given more room than `/tmp` holds
trains a model larger than `/tmp`.

- **Verify:** the tiny weights padded past 100 MiB with a file `academia pack` keeps under `hf/`;
  a started server whose `/tmp` is a filesystem of 64 MiB, once with a writable `/work` of 1 GiB
  and once with no `/work` and `ACADEMIA_WORK` naming a writable folder of 1 GiB; call `train`
  on the padded weights for 2 steps on the device `cpu`. Passes if each result names a weights
  artifact; fails if either runs out of space (drome's FS-565, its `train` half; `ACADEMIA_WORK`
  new).
- **Scenarios:** BS-23

#### FS-22 — A started server trains on the GPU it is given

A started server's run trains on the GPU that `/run/tool/resources.json` lists, as device 0 of
the image's backend (`xpu:0` in the image), and on the CPU only where that file lists no GPU and
the call gives `device` `cpu`; `academia.json` records the device. The call is answered an
error result whose `_meta` holds `drome/class` `capability`, before any step, its reason saying
why: where the file lists no GPU and the call does not give `device` `cpu`, naming `no GPU` and
`cpu`; where it lists a GPU the backend does not see, naming the GPU's kind; where it lists more
than one GPU, naming how many; and where it lists one and the call gives `device` `cpu`. `train`
and `pretrain` choose alike. A run that forgot its GPU so fails at once, rather than training on
the CPU for days.

- **Verify:** on a started server whose `/run/tool/resources.json` lists no GPU, call `train`
  for 20 steps and `pretrain` for 50, each once with the device `cpu` and once with none; and
  call each with no device on started servers whose file lists one GPU of the kind `test-gpu`,
  and two; and `train` with the device `cpu` on one listing one GPU. Passes if the two calls with
  `cpu` and no GPU name weights whose `academia.json` gives the device `cpu`, and every other
  call is an error with the class `capability` and no weights, its reason naming `no GPU` and
  `cpu`, `test-gpu`, `2 GPUs` and `cpu` in turn; fails otherwise. On a GPU: a started server given
  the host's Arc trains on `xpu:0`, which only a host with such a GPU shows (drome's FS-554,
  FS-573, FS-810, and FS-812's last sentence; the two-GPU and `cpu`-with-a-GPU refusals new).
- **Scenarios:** BS-24, BS-25, BS-26

#### FS-23 — At an endpoint, academia's device is its server's

`academia serve --http` takes `--device` naming the device its runs train on; where it is not
given, that device is the first GPU the image's backend finds on the host, and `cpu` where it
finds none. A call's `device` argument that names another device is answered an error result
with the class `capability`, naming both. A call with no `device` trains on the server's.

- **Verify:** a server started with `--device cpu`, called with FS-16's fine-tune with the
  device `xpu:0`, and with no device; and a server started with no `--device` on a host with
  no GPU of the image's backend, called with no device. Passes if the first is an error with the
  class `capability` naming `cpu` and `xpu:0`, the second's `academia.json` gives the device
  `cpu`, and the third's first status is `starting on cpu` and its `academia.json` gives `cpu`;
  fails otherwise. That a server started with no `--device` on a host with an Arc trains on
  `xpu:0` needs that GPU (drome's FS-812).
- **Scenarios:** BS-27, BS-28

#### FS-24 — A run's status says its device, then its step

While a run of `train` or `pretrain` is a task, its `statusMessage` is `starting on <device>`
before its first step, the device it trains on, so that a run on the wrong device is seen while
it runs; then `step <n> of <total>, loss <loss>`, each step at which a checkpoint is due (every
`checkpoint_every` steps, before the last) shown to one `tasks/get` in turn, whether or not the
checkpoint is kept, and the step told anew no less often than every 60 s.

- **Verify:** on a server, call `train` for 40 steps with `checkpoint_every` 10 and the device
  `cpu`, and ask `tasks/get` until the task has ended. Passes if the first status is `starting
  on cpu`, and the statuses name steps 10, 20 and 30 of 40, in that order, before the task's
  status is `completed`; fails otherwise. On a GPU: the first status of a started server given
  the host's Arc is `starting on xpu:0` (drome's FS-808).
- **Scenarios:** BS-26, BS-29

#### FS-25 — `train` resumes from its checkpoint

Every `checkpoint_every` steps `train` writes its checkpoint: on a started server as
`/state/checkpoint.tar`, where `/state` is given; on a server under its `--state` folder, in a
folder named by the digest of the tool and its `model` and `examples` arguments, each file named
by its path taken as the artifact it is copied as, and each list within the list as its entries.
A call that finds a checkpoint made with its own options, base, examples and sequences trains only the steps
after it, and its `academia.json` gives `resumedFrom`, that step; one made with any of them
different it discards, training from step 0, its `academia.json` giving `resumedFrom` null and
`checkpointDiscarded` the first that differs, of the options in order, then `base`, then
`examples`. Neither `checkpoint_every` nor `step_timeout` is among the options compared, nor any
`test_` argument, so that a run ended by its step's limit goes on under a longer one. A run that
ends well leaves no checkpoint. A call stopped by `test_exit_after_step` ends after that step, as
an error with the class `transient`, only in a run that began with no checkpoint.

- **The sequences.** The checkpoint's `run.json` gives `sequences`, the run's `sequenceCount`. A
  checkpoint whose `run.json` has no `sequences`, as one made by an academia that trained a chat
  as one sequence, or gives another number, is discarded as made with other `examples`: its
  steps are not this run's.
- **Discarded** means not read further. The file stays until the run writes its first checkpoint
  in its place, or ends well; a run that fails before either leaves it as it was, for a call with
  its own options to resume from.
- **Runs that share a checkpoint.** On a server, runs of the same `model` and `examples` with
  other options share one checkpoint file, each written whole in place of the other's. None
  resumes from another's. A run that stops can so find its checkpoint replaced, or removed by
  the other's good end, and train from step 0.

- **Verify:** on a server, call the fine-tune for 20 steps with a checkpoint every 5 and
  `test_exit_after_step` 12, then call it again; do so four times, each on a fresh server, the
  second call being the first as it was, with `checkpoint_every` 2, with `step_timeout` 900, and
  with rank 4. And on a started server with an empty `/state`, the first call and then the same
  call again. Passes if each first call is an error with the class `transient`; the call as it
  was and those with `checkpoint_every` 2 and `step_timeout` 900 record 20 steps, `resumedFrom`
  10 and `checkpointDiscarded` null; the one with rank 4 records 20 steps, `resumedFrom` null
  and `checkpointDiscarded` `rank`; and on the started server `/state` holds a file after the
  first call, the second records `resumedFrom` 10, and `/state` is empty after it. And on a
  server: after the first call, the fine-tune with rank 4, a checkpoint every 5, `step_timeout`
  5 and `test_stall_at_step` 3 is an error with the class `capability`, the checkpoint file is
  byte for byte as it was, and the first call made again records `resumedFrom` 10. And with
  `sequences` taken out of the `run.json` of the checkpoint the first call left, the same call
  records 20 steps, `resumedFrom` null and `checkpointDiscarded` `examples`; fails otherwise
  (drome's FS-553, FS-809). What is compared, shared and discarded decided by the owner,
  2026-12-01; that two runs at once can lose each other's checkpoint is said, and not tested.
- **Scenarios:** BS-30, BS-31, BS-32, BS-33, BS-104, BS-105, BS-106

#### FS-26 — `pretrain` answers a model learnt from text alone

A call of `pretrain` given `text`, a list of text items, and one of `steps` and `tokens`, learns
from those items a byte-level BPE tokenizer of at most `vocab` tokens and a decoder in Llama's
shape with the `layers`, `hidden` size and `heads` the call gives, the model's vocabulary being
the tokenizer's size, and answers as `train` does (FS-16), the weights at `weights` and their
`academia.json` at `academia`. That `academia.json` gives `made` `pretrain`; `base` null;
`items`, the digest of every item; `shape`, with `vocab` the tokenizer's size; `vocabAsked`;
`parameters`; `lr`, `warmup`, `batch`, `seed`, `steps` and `tokens` trained; `separator`,
`documents` and `endOfText` (FS-32); `resumedFrom`, `checkpointDiscarded` and `tokenizerFrom`
(FS-31); `loss` at the `first` and the `last` step; `device` and `precision`; `ggufType`,
`q8_0` where not given; `ggufLayers`; and `cacheFreed`.

- **Verify:** on a server, call `pretrain` on 4 text items for 50 steps on the device `cpu`,
  with 2 layers, hidden size 64, 4 heads, a vocabulary of 512, a batch of 4 windows of 128
  tokens, seed 7 and a learning rate of 0.01 (the pretraining); and again asking a vocabulary of 65,536. Passes if
  the first names weights whose `academia.json` holds each of those fields with the values the
  call gave, `base` null, the device `cpu`, `ggufType` `q8_0`, `tokens` 25,600, `parameters`
  the count of the parameters in its `hf/model.safetensors`, and a last loss below its first,
  whose `hf/tokenizer.json` is a BPE of 512 tokens; the second's tokenizer has fewer than 65,536
  tokens, its `academia.json` giving `vocabAsked` 65,536 and `shape.vocab` the tokenizer's size,
  which is the number of rows of the embedding in its `hf/model.safetensors`; and the image's
  llama.cpp loads each `model.gguf` and completes 1 token; fails otherwise (drome's FS-567,
  FS-805).
- **Scenarios:** BS-34, BS-35

#### FS-27 — The GGUF tokenizes as the model's own tokenizer

The `model.gguf` of a weights artifact `pretrain` answers splits a text into the same tokens as
the tokenizer in its `hf/`. A model served through its GGUF whose tokens differ from those it
was trained on reads text it never saw.

- **Verify:** the pretraining's weights and three texts: the first of its text items, a line of
  English prose, and a string of 64 printable characters drawn once from seed 7. Passes if the
  image's llama.cpp and Transformers give the same token ids for each, neither adding a
  start-of-text token; fails otherwise (drome's FS-568).
- **Scenarios:** BS-36

#### FS-28 — A pretrained model is a base `train` takes

The weights artifact `pretrain` answers holds a chat template in its tokenizer, and `train`
takes it as `model` as it takes a packed base.

- **Verify:** the pretraining's weights; on a server, call `train` with them as `model`, 8 training
  examples, 2 steps and the device `cpu`. Passes if the result names a weights artifact whose
  `academia.json` gives `made` `train` and `base` the pretrained weights' digest; fails otherwise
  (drome's FS-569, its `train` half).
- **Scenarios:** BS-37

#### FS-29 — `pretrain` reads no weights, and needs text and a shape

A call of `pretrain` is answered an error result with the class `capability`, before it reads
any item, its reason saying why: where an artifact of `text` is a weights artifact, naming that
artifact's digest, since a model learnt from text alone has no base; where `text` is an empty
list, saying it was given no text; and where the options are no model's shape, naming the
options at fault, such as a `hidden` size that is not a multiple of `heads`.

- **Verify:** on a server, call `pretrain` for 50 steps on the device `cpu` with 4 text items
  and the tiny weights as `text`; with `text` an empty list; and with 4 text items, hidden size
  64 and 5 heads. Passes if each is an error with the class `capability` and no weights, its
  reason naming the tiny weights' digest, then `no text`, then `hidden` and `heads`; fails
  otherwise (drome's FS-570; the shape new).
- **Scenarios:** BS-38

#### FS-30 — An item that is not text is complained of, before the tokenizer

`pretrain` reads every item before it learns its tokenizer, which on a real corpus takes
minutes. When an item is not UTF-8 or is empty, the call is answered a complaint about that
item, its reason holding `UTF-8` or `empty`, and no tokenizer is learnt, no step trained and no
checkpoint written.

- **Verify:** on a started server with an empty `/state`, call `pretrain` for 50 steps with a
  checkpoint every 10 and the device `cpu` on 4 text items and, in turn, an item of invalid
  UTF-8 bytes and an empty item. Passes if each answer is a complaint naming that item's digest,
  its reason holding `UTF-8`, then `empty`; no status of the run names a step; and `/state` is
  empty; fails otherwise (drome's FS-571, FS-811).
- **Scenarios:** BS-39

#### FS-31 — `pretrain` resumes from its checkpoint, with its tokenizer

`pretrain` writes its checkpoint as `train` does (FS-25), keyed as there by its `text` argument,
holding its tokenizer with the training state. A call that finds a checkpoint made with its own
options and items trains only the steps after it, with that tokenizer, its `academia.json`
giving `resumedFrom` that step and `tokenizerFrom` `checkpoint`; one made with any of them
different, `checkpoint_every` among them, it discards, training from step 0 with a tokenizer
learnt again, `resumedFrom` null, `tokenizerFrom` `items` and `checkpointDiscarded` the first
that differs. A tokenizer learnt again need not be the same, and weights trained on one
tokenizer's ids are meaningless under another's.

- **Verify:** on a server, call the pretraining with a checkpoint every 10 and
  `test_exit_after_step` 25, then call it again; do so twice, each on a fresh server, the second
  call being the first as it was, and with hidden size 32. Passes if the first is an error with the class `transient`; the
  call as it was records 50 steps, `resumedFrom` 20 and `tokenizerFrom` `checkpoint`; and the
  one with hidden size 32 records 50 steps, `resumedFrom` null, `tokenizerFrom` `items` and
  `checkpointDiscarded` `hidden`; fails otherwise (drome's FS-572, FS-809).
- **Scenarios:** BS-40, BS-41

#### FS-32 — `pretrain` reads an item as the documents a separator line divides

Given `separator`, one line, `pretrain` splits each item into documents at every line equal to
it, which it drops, and follows every non-empty document with `<|endoftext|>`; without it, an
item is one document. It learns its tokenizer and makes its token stream document by document,
never holding an item's text whole. Its `academia.json` gives `separator`, `documents`, the
number of documents, and `endOfText`, the number of `<|endoftext|>` tokens in its token stream.

- **Verify:** on a server, call `pretrain` for 2 steps on the device `cpu`, in the pretraining's shape,
  on one item of 3 documents each after a line `---`, once with `separator` `---` and once
  without; and on a started server limited to 2,048 MiB of memory, on one item of 32 MiB of such
  documents with `separator` `---`. Passes if the first's `academia.json` gives `separator`
  `---`, `documents` 3 and `endOfText` 3, the second's `separator` null, `documents` 1 and
  `endOfText` 1, and the third names a weights artifact; fails otherwise (drome's FS-583).
- **Scenarios:** BS-42, BS-43

#### FS-33 — Training frees its backend's cache after every step

On a GPU, `train` and `pretrain` return to the device, after every step, the memory their
backend holds and no longer uses. The `academia.json` of their weights gives `cacheFreed`, the
number of times they did: the steps the run trained on a GPU, and 0 on the CPU. A run that does
not free it grows its backend's reserved memory until a step hangs.

- **Verify:** on a server, the fine-tune of FS-16 and the pretraining of FS-26, each on the
  device `cpu`. Passes if each `academia.json` gives `cacheFreed` 0; fails otherwise. On a GPU:
  a started server given the host's Arc, the same calls with no device give `cacheFreed` 20 and
  50, which only a host with such a GPU shows; the CUDA image is part 4's (drome's FS-742).
- **Scenarios:** BS-26, BS-44

#### FS-34 — A step that does not finish ends the run with a reason

`train` ends its run when a step has not finished `step_timeout` seconds after it began: it
stops its training process and every process it started, keeps the checkpoint already written,
and answers an error result with the class `capability`, its reason naming the step, the tokens
of that step's sequence and the seconds. `step_timeout` is 600 where not given, and 0 means no
limit. A step that hangs so ends in minutes, not at a run-time limit hours later; the class is
not `transient`, since a run resumed would reach the same sequence.

- **Verify:** on a started server with an empty `/state`, call `train` on one training example
  of one answer for 20 steps with a checkpoint every 2, `step_timeout` 5, the device `cpu` and
  `test_stall_at_step` 3, which stops the step from computing; then the same call without
  `test_stall_at_step`. Passes if the first is answered within 60 s an error with the class
  `capability`, its reason naming step 3, the sequence's tokens and 5 s, with no weights, and no
  training process is left in the container; and the second records `resumedFrom` 2; fails
  otherwise (drome's FS-743).
- **Scenarios:** BS-45

#### FS-35 — `train` ends with a reason before its memory limit

Before each step, `train` reads the memory of the container it runs in; when the memory the
kernel cannot take back is 90% of the container's limit or more, it ends the run with an error
result whose class is `budget`, its reason beginning `memory` and naming the MiB held, the
limit, the step and the most tokens a step of this run has trained. The checkpoint already
written is kept. A container with no memory limit is not read. A process the kernel kills at
that limit is FS-68's.

- **Verify:** on a started server limited to 2 GiB of memory with an empty `/state`, call
  `train` for 20 steps with a checkpoint every 2, the device `cpu` and `test_held_mib` `5:1900`,
  which reads the container as holding 1,900 MiB before step 5; then the same call without
  `test_held_mib`. Passes if the first is an error with the class `budget`, its reason beginning
  `memory` and naming 1900, 2048 and step 5, with no weights; and the second names weights whose
  `academia.json` gives 20 steps and `resumedFrom` 4; fails otherwise (drome's FS-744).
- **Scenarios:** BS-46

#### FS-36 — A trial run measures a run before it is made

A call of `train` with `trial` N and the arguments of the run it measures trains N steps on the
N longest sequences by tokens, or on all where there are fewer, longest first, merges and
converts the model as a full run does,
and answers in place of weights a report, `trial.json`, at `report`: `made` `trial`; the
`steps`, each with its sequence's `tokens`, those of them the loss counts as `learnt`, and its
`seconds`; `stepSeconds`, the `longest` and
the `mean`; `saveSeconds`, what the merge and the conversion took; `memory`, the container's
`limitMiB` and the most it held, `peakMiB`, or null where it has no limit; `device` and
`precision`; and `overLimit` (FS-37). It reads and writes no checkpoint. A memory limit, a
length and a time are so measured, not guessed.

- **Verify:** on a started server limited to 4 GiB of memory with an empty `/state`, call
  `train` with `trial` 3 on 8 training examples of one answer each and different lengths, and
  the device `cpu`.
  Passes if the result names a `report`, one JSON document, and no `weights`; the report gives 3
  steps whose tokens are those of the 3 longest sequences, longest first, each with `learnt`
  above 0 and below its tokens, and seconds above 0, `stepSeconds.longest`, `stepSeconds.mean` and `saveSeconds` above 0, `memory.limitMiB`
  4096 and `memory.peakMiB` above 0 and at most 4096, the device `cpu` and a precision; and
  `/state` is empty; fails otherwise (drome's FS-745, FS-805). `learnt`, with several answers:
  FS-67's Verify.
- **Scenarios:** BS-47, BS-99

#### FS-37 — A trial run lists every sequence over the length limit

In a trial run, a sequence longer than `max_seq_len` is not complained of: the report's
`overLimit` lists each, with its artifact's digest as `item`, its `line` where the artifact
holds JSON Lines and null where it does not, its answer's number as `message`, counted from 0,
and its `tokens`, and the steps are trained on the longest of the others. Every other complaint
of FS-17 is made as in a run.

- **Verify:** on a server, 8 training examples and two more whose one sequence is of 600 and of
  700 tokens, given a `max_seq_len` of 512 and the device `cpu`; call `train` with `trial` 3,
  and without. Passes if the trial's report lists under `overLimit` exactly those two, with their
  digests, `line` null, their answers' `message` and 600 and 700 tokens, and no step above 512
  tokens; and the call without `trial` is a complaint whose reason holds `512`. Then one
  artifact of JSON Lines whose line 2 holds two answers, as messages 1 and 3, the second's
  sequence alone above 512 tokens; the same two calls. Passes if the trial lists exactly that
  sequence, with `line` 2 and `message` 3, and a step trains the line's first answer; and the
  call without is a complaint whose reason holds `line 2`, `message 3`, its tokens and `512`;
  fails otherwise (drome's FS-746; by sequence, and `message`, new).
- **Scenarios:** BS-48, BS-103

#### FS-38 — A GGUF academia writes declares the layers it holds

The `model.gguf` of `train` and of `pretrain` declares as its block count the number of layers
whose tensors it holds. Where the model's configuration declares next-token prediction layers
and the saved model holds none of their tensors, the GGUF declares none: it has no
`nextn_predict_layers`, and each of its per-layer arrays has the block count's length. The
`academia.json` gives `ggufLayers`, that number.

- **Verify:** on a server, the fine-tune of FS-16 and the pretraining of FS-26. Passes if each
  `model.gguf` holds a tensor of every layer below its block count and of none at or above it,
  has no `nextn_predict_layers`, and its `academia.json` gives `ggufLayers` equal to that block
  count, 2 for the tiny model; fails otherwise. A base whose configuration declares such a
  layer, as Qwen3.5's does, is no fixture of this suite (drome's FS-750).
- **Scenarios:** BS-49

#### FS-39 — A GGUF that declares a layer it does not hold fails the run

After writing a GGUF, `train` and `pretrain` read it back. When a layer below its block count
has no tensor, a tensor belongs to a layer at or above it, or an array among
`attention.head_count`, `attention.head_count_kv`, `expert_used_count` and
`feed_forward_length`, under the model's architecture, has another length, the call is answered an error result with the class `capability`, its reason naming the
block count and the first layer at fault, and no weights. A file one llama.cpp loads and another
refuses is so caught before it is answered. Those four are the keys whose array llama.cpp
v0.8.0 requires to be of the block count's length for every architecture. Nothing in a file says
which of its other arrays are for each layer.

- **Verify:** on a server, the fine-tune of FS-16 with `test_gguf_extra_layer` true, which
  makes its GGUF declare one layer more than it holds. Passes if the answer is an error with the
  class `capability`, its reason naming 3 layers and layer 2, and no weights; fails otherwise
  (drome's FS-751).
- **Scenarios:** BS-50

#### FS-66 — A failure of academia's own is `transient`

Where a call ends because academia itself fails, in a way no other requirement names, it is
answered an error result of the class `transient`, whether the failure is in the server's own
process or is that of a process that trains or lays cases out and ends without saying why. A
call that ends at once, such as `validate`, is answered so too, and the server goes on
answering. The text says what failed. Of a failure in the server's own process, the whole error
is written to its standard error. What academia cannot explain may be gone at another try, and a
drome bounds its retries.

- **Verify:** on a server, with the device `cpu`, call in turn the fine-tune and the pretraining
  with `test_end` `server:error` and with `training:killed`; `answer` with the tiny weights and 3
  cases and `server:error` and `layout:killed`; `validate` on a chat file of one good example
  with `server:error`; and the fine-tune with `server:error`, declaring no tasks, viewed once it
  has ended. Passes if each is an error of the class `transient`, the view's `error` among them,
  its text holding `inside academia` where the server failed, and naming the process that ended
  where one did; with `server:error`, the server's standard error holds a traceback; and after
  each, `validate` on that file, with no `test_end`, answers `pass`; fails otherwise. Decided by
  the owner, 2026-12-01. (new)
- **Scenarios:** BS-88

#### FS-68 — A process killed at its container's memory limit ends the call `budget`

Where the kernel kills a process academia started for a call, the container has a memory limit,
and its count of processes killed for want of memory (`oom_kill` of its cgroup's
`memory.events`, which also counts kills for a limit outside its own) is higher than it was when
that process was started, the call ends with an error of the class `budget`,
its reason beginning `memory` and naming that process and the limit in MiB. So it is with every
such process: the training process, the one that lays cases out, the completer, the converter
and the quantizer. This goes before FS-66 and FS-69. A converter or quantizer killed otherwise by SIGKILL ends the call `transient`, and one that
ends in any other way that is an error, its own abort among them, ends it `capability`, as does
the GGUF it wrote wrong (FS-39): the same model would end it so again. In a container with no
limit, a kill for want of memory has the class the rest of this requirement, FS-66 or FS-69
gives; in one with a limit, a kill by the host's own is `budget` too. A GPU that runs out of its
own memory is not told apart so.

- **Verify:** on started servers limited to 2 GiB of memory, with no swap, and given no GPU,
  with the device `cpu` where the tool takes one, call in turn with `test_end`: the fine-tune
  and the pretraining with `training:memory`; the fine-tune with `converter:memory`; the
  fine-tune with `gguf_type` `q4_k_m` and `quantizer:memory`; and `answer` with the tiny weights
  and 3 cases and `layout:memory`, `completer-loading:memory` and `completer-answer:memory`.
  Passes if each is an error of the class `budget`, its reason beginning `memory` and naming
  that process and 2048, with no weights and no answers, and after each the server answers
  `validate` on a chat file of one good example with `pass`. And on a server, the fine-tune with
  `converter:killed`, and with `gguf_type` `q4_k_m` and `quantizer:killed`, each of the class
  `transient`; and the same two calls with `:error` in place of `:killed`, each of the class
  `capability`; fails otherwise. Decided by the owner, 2026-12-01. (new)
- **Scenarios:** BS-89, BS-90

#### FS-70 — A server that starts removes what ended academias left

Each server, and each run of `academia pack`, has an id of its own, drawn at random as it starts
and used by no other. It is not its process number, which is 1 in every container. Every
temporary file and folder it makes has that id in its name. Before any is made in a folder, it
takes a lock on a file there named by the id. The processes it starts for calls hold the lock
too, so the system lets go of it once all of them have ended, however they end. It removes a
folder's lock file, and only then lets go of it, once it has nothing temporary there and no
process of a call can make any there, and before it answers the call that was the last to need
it; so a `/state` with no checkpoint is empty once its call is answered. When it ends by itself,
it removes its lock files and the temporary folder of a server with no `--state`, unless a
process it started still runs.

As it starts, and before it answers requests, a server looks in the folders it uses: its
`--state` folder, with its artifacts and its checkpoints' folders, or a started server's
`/state`; `out/` under `--files`; the folder its scratch files go to (FS-21); and, where it has
no `--state`, the temporary directory, for the temporary folders of others that had none. It
does not look in a started server's `/out`, which a drome makes anew for each. Where it can take
the lock of an id, whoever made it has ended: it removes every temporary file and folder with
that id there, and then the lock's file. Where it cannot, it removes nothing of that id.

- **A lock counts only on the file that still has its name.** Once it has the lock, the server
  or `pack` whose id it is, or a server that cleans up, checks that the name still is the file it locked. Where it
  is not, the first starts again, and the other removes nothing. Where an id has no lock file,
  nothing of that id is removed.
- **No whole artifact, checkpoint or file under `out/` is ever removed so**, save those within a
  temporary folder that goes whole, the one of a server with no `--state`, which lasts as long as
  its server.
- **What cannot be removed** is named on standard error with why, its lock file stays, so that a
  later start tries again, and the server starts.
- **Where it holds.** Servers on one host may share any of these folders, in containers or not.
  A folder shared by several hosts over a network is not supported, since its locks may not hold
  between them. What an academia before this requirement left has no id, and is never removed.

- **Verify:** servers given in turn the same `--state`, `--files` and `ACADEMIA_WORK` folders,
  the device `cpu`. On the first, a fine-tune ends well; then one with rank 4, a checkpoint
  every 2, `step_timeout` 0 and `test_stall_at_step` 5 is stalled at step 5, and half the bytes of an artifact have been sent by `PUT`, and its partial file is there; every
  process of it is killed with SIGKILL. Passes if
  a scratch folder and a partial artifact are then left; once the second answers requests, no
  temporary file or folder of the first's is left, nor its lock's file, and every whole artifact,
  file under `out/` and checkpoint is byte for byte as it was; and the stalled call made again
  with no `test_stall_at_step` records `resumedFrom` 4. With the first still running its stalled run and receiving that `PUT`, its partial file there,
  and working on a run of 4,000 steps, as a second is started on the same folders, passes if, once
  the second answers requests, the first keeps its stalled run's scratch folder, the run of 4,000
  steps is still working, the `PUT` is answered 204 once the rest is sent, and that run then ends
  well. With the first run under another process that is its container's first and outlives it, such
  as a shell, the server's process alone killed, and its stalled training process still there, passes if a second's start leaves that run's
  scratch folder, and, once that process is killed too, a third's start removes it. A server
  with no `--state` killed while it serves, and another with none started with the same
  temporary directory: passes if the first's temporary state folder is gone. `academia pack` on the tiny weights'
  files padded past 100 MiB, killed once its scratch folder is there, and a server started with
  its `ACADEMIA_WORK`: passes if that folder is gone. A left scratch folder one of whose
  folders is a mount point in the second server's container: passes if the second serves, its standard error naming that folder, and once a
  third is started with no such mount, the scratch folder is gone. And a started server given folders as its `/state` and
  `/work`, killed with a run stalled as above, and another given the same: passes if, once the
  second answers requests, no temporary file or folder of the first's is left, and
  `/state/checkpoint.tar` is as it was; fails otherwise. Decided by the owner, 2026-12-01. (new)
- **Scenarios:** BS-91, BS-92, BS-93, BS-94, BS-95, BS-96, BS-97

### Decided in part 2

- **No requirement of its own for the arguments.** `train`'s and `pretrain`'s `inputSchema` are
  part 1's FS-2 (drome's FS-804); this part says what each argument does.
- **Digests in `academia.json` are bare hex**, as built: `base`, `examples` and `items` give 64
  hexadecimal digits; a result and a complaint name `sha256:<hex>`.
- **Six `test_` arguments**, taken and not listed: `test_exit_after_step` (FS-25, FS-31),
  `test_stall_at_step` (FS-34), `test_held_mib` (FS-35), `test_gguf_extra_layer` (FS-39),
  `test_copy_after` (FS-71) and `test_end` (FS-66, FS-68, FS-69). None is compared when a
  checkpoint is resumed. `test_copy_after` and `test_end` came with `specs-v5`: what they bring
  about cannot be timed, or made to happen, from outside.
- **Where a checkpoint lives**, as built: a started server's `/state/checkpoint.tar`; a server's
  `<state>/<digest of the tool and its keyed arguments>/checkpoint.tar`. A server started with
  no `--state` keeps none; "a server" always has one.
- **`pretrain` compares `checkpoint_every`; `train` does not.** drome's FS-572 compared every
  option, and drome's change to FS-553 (#314, 5) was `train`'s alone; kept as built. The owner
  may wish the two alike.
- **The step's time limit and the memory guard are `train`'s alone**, as drome's FS-743 and
  FS-744 had them; `pretrain` frees its cache (FS-33) but has neither.
- **`specs-v5`, decided by the owner, 2026-12-01:** a sequence for each answer, with what a step,
  an epoch and `max_seq_len` then mean (FS-67, FS-16 to FS-20, FS-34 to FS-37); the checkpoint
  (FS-25); the weights' chat template (FS-17); `transient` and `budget` (FS-66, FS-68); and what
  a start removes (FS-70). Settled at its writing, for the owner's approval with the rest:
  `learnt` in a trial's report (FS-36), which shows from outside what the loss counts;
  `sequences` in the checkpoint's `run.json` (FS-25); messages counted from 0, as the reasons for
  a message's shape already count them; and, where a template asked for an answer writes no
  heading of its own, the heading being part of what is learnt (FS-67), since the model then
  has to write it; and a converter or quantizer that aborts by itself being `capability`
  (FS-68).
- **"The unit's memory" is the container's**: its cgroup's limit and what it holds.
- **Refusals the code settled**: two GPUs, and `cpu` with a GPU given (FS-22); `model` not a
  weights artifact, a complaint (FS-17); a shape that is no model's, `capability` (FS-29);
  `pack` without `config.json` or `*.safetensors` (FS-15).
- **Scratch space**: `ACADEMIA_WORK`, then `/work`, then the temporary directory (FS-21). `/work`
  is no folder of TOOLS.md's T-13; a client that starts academia may give one.
- **Thinking off is shown from outside**, by a trial's tokens, in place of drome's unit test
  (FS-19).
- **GPU scenarios are tagged `@gpu`** and run only on a host with an Arc (BS-26, BS-28); CI,
  having no GPU, skips them. drome's example runs under test/examples/ are not carried.

## Not carried over

- **drome's FS-546, drome's FS-547, drome's FS-556, drome's FS-557** (a node's `model` input, and its rejection at admission):
  drome's. academia is given `model` as an artifact and knows no Model.
- **drome's FS-548** (reading weights is using them, for labels): drome's labels.
- **drome's FS-549** (an artifact of 16 GiB through the store and a unit unchanged): drome's store and
  units; how academia takes and makes artifacts is part 1's.
- **drome's FS-559** (a complaint about a Dataset item asks a person): drome's. academia's half, the
  complaint itself, is in FS-17 and FS-30.
- **drome's FS-555, drome's FS-579, drome's FS-580** (`academia check` judging manifests and repairs): `check` leaves
  (DESIGN.md, B (b)); judging is part 3's `answer`. drome's FS-564's, drome's FS-565's and drome's FS-569's halves about
  `check` go to part 3, for `answer`.
- **drome's FS-575 to drome's FS-578** (`academia corpus`, its inputs, and `append`): removed with the move.
- **drome's FS-581, drome's FS-582** (the image's zstd layers and size): part 4, the image.
- **drome's FS-803** (the tool check), **drome's FS-804** (the arguments), **drome's FS-813** (the skill): part 1.
  drome's FS-805's `corpus` half is removed.
- **drome's FS-806** (a node trains by calling the tool with `drome-call`): drome's.
- **drome's FS-807** (`academia train`, `pretrain` and `corpus` as commands exit 2, naming `academia
  serve`): not carried, under the fresh start (DESIGN.md, E); part 1 or part 4 may keep it if the
  owner wants the hint.
- **drome's FS-810's and drome's FS-811's drome half** (`drome-call` ending the attempt with the class, and
  calling `drome_complain`): drome's. academia's half, the error result with its class or its
  complaint, is in each requirement here.
- **drome's FS-809's `stateKey` in a `Tool` manifest**, drome's FS-744's source `task` and drome's FS-340, and drome's FS-743's
  re-running rule (drome's FS-347): drome's.

## Part 3 — Judging

Two tools of `academia serve` are judging calls (TOOLS.md, T-17): `answer` answers cases with a
model's weights, and `validate` names what `train` or `pretrain` would refuse in a training file.
A caller judges with them. academia knows no caller: it is given an artifact and, for `answer`,
cases, and it answers in one of T-17's shapes. Judging an answer is the caller's: academia holds
no judge of its own.

`answer` replaces `academia check --cases`, and `validate` replaces the command `academia
validate` that read `/run/drome/output`. The command `academia validate` stays, for a person, with
its file named.

Terms used here:

- **A case**: one line of a `cases` artifact, `{"case": <n>, "item": <the case>}` (T-17). Its
  number is the line's `case`; its item is what is answered.
- **An answer**: the text the weights complete for one case.
- **The resources file**: `/run/tool/resources.json` of a started server (T-13). Its `gpus` is a
  list of GPUs, each an object with its `kind`; its `cpus` is the processors the server is given.

#### FS-40 — `answer` answers every case, the model loaded once

`answer` takes `weights`, one artifact, a weights tar holding `model.gguf` as `academia pack`
and `train` write it, and `cases`, one artifact of JSON lines, each `{"case": <n>, "item": <the
case>}`. It loads `model.gguf` once with academia's completer and answers each case in the order
of its lines. Its result's `structuredContent` is `{"answers": [{"case": <n>, "answer": <text>}]}`,
one entry for each line, each naming its line's `case`, and nothing else. The server writes to
standard error, once for each call, the line `academia answer: model.gguf loaded on <device>`.

- **Verify:** on a server, the client calls `answer` with the tiny weights and a cases artifact of
  three lines, numbered 4, 7 and 9, each a different user message. Passes if the call completes
  with three answers, naming cases 4, 7 and 9 in that order, each a text; `structuredContent`
  holds no other key; and the server's standard error holds the load line exactly once; fails
  otherwise. (drome's FS-716, its `--cases` form; the answers' shape is T-17's)
- **Scenarios:** BS-51

#### FS-41 — A case is chat messages, completed greedily with thinking off

A case's item is a JSON object holding `messages`, a list of chat messages `{"role", "content"}`,
its own system prompt among them where it has one, and optionally `seed`, a whole number.
`answer` lays the messages out through the chat template of the weights, with the generation
prompt added and `enable_thinking` false, and adds no message of its own. It completes greedily,
up to the model's end of turn or 2,048 tokens. The same case gives the same answer, whatever its
`seed`.

- **Verify:** the tiny weights, and cases 1 and 2 holding the same messages with the seeds 0 and
  5, and case 3 other messages; the client calls `answer` with them twice. Then weights made by
  `academia pack` from the tiny model with a chat template that raises an error unless
  `enable_thinking` is false, called with case 3. Passes if answers 1 and 2 are equal, each
  answer of the second call equals that of the first, and the last call completes with one
  answer; fails otherwise. (drome's FS-716 and FS-564)
- **Scenarios:** BS-52

#### FS-42 — `answer` runs as a task

To a client that declares tasks, `answer` is answered with `resultType` `task` within 30
seconds, however large a file named by its path (FS-71). The task's `statusMessage` is `starting on <device>` until the first case is answered,
and then `case <i> of <n>`, the cases answered and the cases given. `tasks/cancel` makes the task
`cancelled` within 30 seconds, and the completer's process has ended. To a client that declares
no tasks, `answer` is answered with a run's key, which `view` reads and `cancel` stops, as part 1
says of `train`.

- **Verify:** on a server, the client calls `answer` with the tiny weights and three cases, and
  asks `tasks/get` until the task ends; it calls `answer` with 200 cases and sends `tasks/cancel`
  once a status names a case; and a client declaring no tasks calls `answer` with the three cases
  and reads the run with `view` until it ends. Passes if the first is a task within 30 seconds,
  each of its status messages is `starting on cpu` or `case <i> of 3`, and it completes with three
  answers; the second is `cancelled` within 30 seconds and no `academia-complete` process is left
  in the server's container; and the third is answered at once with a `run`, whose `view` ends
  `completed` with a result holding the three answers; fails otherwise. (new; T-6 to T-10) With
  files named by their paths: FS-71's Verify.
- **Scenarios:** BS-53, BS-84

#### FS-43 — `answer` refuses weights it cannot load

Where `weights` is not a weights tar, or is one that holds no `model.gguf`, or no chat template,
or one that is no template, such as one that does not parse, `answer` ends with an
error result whose `_meta` holds `drome/complaint`, naming the weights artifact, as `train`
complains of its `model` (FS-17). Its reason says which: `not a weights artifact`, `holds no
model.gguf`, or why its `chat template` cannot be used, before any case is laid out. No case is
answered, and the completer is never started. A call with no `weights`
or no `cases`, or with either given as a list, is refused at the call, with the class
`underspecified` and no task, as part 1 says of any argument the schema does not allow.

- **Verify:** the client calls `answer` with three cases and, as `weights`, the cases artifact
  itself; then with the tiny weights with `model.gguf` taken out of the tar; then with the tiny
  weights and no `cases`. Passes if the first two end with a complaint naming that call's weights
  artifact, the first's reason holding `not a weights artifact` and the second's `holds no
  model.gguf`; the third is a complete result, `isError` true, of the class `underspecified`,
  naming `cases`, and no task; and the server's standard error holds no load line; fails
  otherwise. (drome's FS-716, as `academia check --cases` refused such weights) The chat
  template: FS-17's Verify, the same weights given to `answer` with three good cases.
- **Scenarios:** BS-54, BS-98

#### FS-44 — `answer` refuses cases it cannot answer, naming the line

`answer` reads every line of `cases` before it loads the model. It refuses the whole call where
the artifact has no line; where a line is not a JSON object `{"case", "item"}`, its `case` a
whole number of at least 1 that no other line has; where an item is not an object, or holds no
`messages`, or a message that is not `{"role", "content"}` with one of `train`'s roles and some
text; where a `seed` is not a whole number; and where the template of the weights, itself one
that can be used (FS-43), cannot lay a case out. A whole number, here a case's or a seed's, is
written with no decimal point and no exponent: neither `1.0` nor `1e0` is one. The result is a complaint naming the cases artifact (T-11), its reason beginning `line
<l>` and, where the line names one, `case <n>`, then why; for an artifact with no line, the
reason is `the cases hold no case`. No case is answered.

- **Verify:** the client calls `answer` with the tiny weights and, in turn, cases artifacts whose
  line 2 is not JSON; whose case 5, on line 2, has an item with no `messages`; whose lines 1 and
  3 both name case 3; whose case 1 has the `seed` `"x"`; whose case 1 has the `seed` `1.0`; whose case 1 has the `seed` `1e0`; whose line 1 gives its
  case as `1.0`; and that is empty. Then weights packed
  from the tiny model with a template that raises an error on a `system` message, with a case 1
  holding one. Passes if each call ends with a complaint naming its cases artifact, the reasons
  beginning `line 2`, `line 2, case 5`, `line 3, case 3`, `line 1, case 1`, `line 1, case 1`, `line 1, case 1`, `line 1`, `the cases hold no case`, and `line 1, case 1`; no call answers a case; and the
  server's standard error holds no load line for the first eight; fails otherwise. (drome's FS-716, where a case with no
  messages was the Check's error)
- **Scenarios:** BS-55

#### FS-45 — `answer` answers on the device the server is given

A started server answers on the first GPU the resources file lists, through the GPU build of the
completer with every layer of the model on it. Where the file lists no GPU, or there is no such
file, it answers on the CPU, through the CPU build, with as many threads as the whole number of
the file's `cpus`, at least 1, and 4 where it gives none. A server at an endpoint answers on its
`--device` (part 4): on a GPU as above; on `cpu` with as many threads as the processors the
server may run on. The result's `_meta` holds `academia/device`: `{"device", "gpuKind",
"threads"}`, the device `cpu` or the backend's device such as `xpu:0`, the GPU's kind where the
resources file names one and else null, and the threads on the CPU and else null.

- **Verify:** a started server with no resources file; one whose file is `{"cpus": 2}`; one whose
  file is `{"cpus": 1.5}`; and a server started with `--device cpu` in a container limited to
  processors 0 to 2. Each answers two cases of the tiny weights. Passes if every call completes
  with two answers and `academia/device` gives `cpu` with 4, 2, 1 and 3 threads in turn; fails
  otherwise. On a real GPU only: a started server on homelab's Arc, its resources file listing
  one GPU of the kind `arc`, gives the device `xpu:0` and the kind `arc`. (drome's FS-734 and
  FS-736)
- **Scenarios:** BS-56, BS-57

#### FS-46 — A GPU `answer` cannot use is the call's error, never the CPU

Given a GPU, where the completer finds no device for it, or cannot load the model on it or make
its context before its first answer, `answer` ends with an error result of the class
`capability` (FS-69). Its text names
the GPU, by its kind or its device, and why. No case is answered, and it never answers on the CPU
instead. The CUDA image holds no GPU build of the completer (part 4): every call given a GPU
there ends so, before the model is loaded, its text saying the image answers on the CPU alone.

- **Verify:** a started server of the image whose resources file lists one GPU of the kind
  `test`, with no device behind it; and the same of the CUDA image. Each is called with two cases
  of the tiny weights. Passes if each call ends `isError` true with the class `capability`, the
  text naming `test`, the first saying no SYCL device was found and the second that the image
  answers on the CPU alone, with no `answers`; fails otherwise. (drome's FS-735, and FS-733's
  CUDA image)
- **Scenarios:** BS-58, BS-59

#### FS-69 — How `answer` ends when its completer does

Where the completer ends before every case is answered, `answer` ends with an error and no
`answers`. Before the model is loaded, however the completer ends, the class is `capability`,
the text saying that the model could not be loaded, or what FS-46 says where no device is found.
Once it is loaded, where the completer reports before the first answer that no context can be
made for the model, the class is `capability`, the text saying so. Any other end, one that is
killed as it makes the context among them, is `transient`, the text saying after how many answers. It is so on a GPU and on the
CPU alike. FS-68 goes before this, and a cancelled call is cancelled (FS-42).

- **Verify:** on a server, `answer` with the tiny weights, 3 cases and, in turn, `test_end`
  `completer-loading:error`, `completer-loading:killed`, `completer-context:error`, `completer-context:killed`, `completer-answer:error` and
  `completer-answer:killed`. Passes if each ends `isError` true with no `answers`, the first three
  of the class `capability`, their texts saying `could not be loaded`, `could not be loaded` and
  `no context could be made`, and the last three of the class `transient`, their texts saying
  `after 0 answers`, `after 1 answers` and `after 1 answers`. On a real GPU only: a started server on
  homelab's Arc, its resources file listing one GPU of the kind `arc`, ends the third call as
  the server does, its text naming `arc`; fails otherwise. The same on a GPU and the CPU decided
  by the owner, 2026-12-01 ("use capability for both"). (new)
- **Scenarios:** BS-107

#### FS-47 — `validate` names every chat example `train` refuses by its shape

`validate` takes `file`, one artifact, and `kind`. With the kind `chat` it reads the file as
`train` reads an item of `examples` (part 2): one JSON document, or JSON Lines. It judges each
example by the function `train` judges a shape with, and answers `{"result": "fail", "why"}`
where one or more are refused, `why` holding one line for each, in file order: `line <n>: not a
training example: <reason>`, or `not a training example: <reason>` for an item that is one
document, with `train`'s own reason. That line is, whole, the `reason` of `train`'s complaint
about the artifact, where that example is the first that `train` refuses. Where none is refused
it answers `{"result": "pass", "why"}`, `why` saying so. Its `structuredContent` holds nothing else. It ends in the call, with
`resultType` `complete`, to a client that declares tasks or not.

- **Verify:** the client, declaring tasks, calls `validate` with the kind `chat` on a JSON Lines
  file of 10 lines, whose line 3 ends with a `user` message, line 6 is not JSON and line 9 has the
  role `tool`; then on the same file without those three lines. Then each item that part 2's
  scenarios have `train` refuse for its shape, and each that they have it accept. Passes if the
  first is complete with `fail` and three lines naming lines 3, 6 and 9, each line, whole, the
  reason of `train`'s complaint about the same file with the other two lines left good; the second
  is `pass`; each item `train` refuses is `fail`, its one line being, whole, the reason of
  `train`'s complaint, and each it accepts is `pass`; and no answer is a task; fails otherwise. (drome's FS-630 and FS-631)
- **Scenarios:** BS-60, BS-61

#### FS-48 — `validate` names a corpus file `pretrain` refuses

With the kind `corpus`, and optionally `separator`, one line, `validate` reads the file as
`pretrain` reads an item of `text`. It answers `fail` with the line `not a text item: <reason>`
for a file `pretrain` refuses, empty or not UTF-8, the reason naming the first byte that does not
decode, counted from 0; with a separator, `fail` with the line `no document: every line is white space or the
separator` for a file that holds no document; and `pass` otherwise.

- **Verify:** the client calls `validate` with the kind `corpus` on an empty file, a file whose
  byte 40 does not decode as UTF-8, a file of `---` lines alone with the separator `---`, and a
  file of two documents divided by `---` with that separator. Passes if the first three are `fail`
  with their line, the second naming byte 40, and the fourth `pass`; fails otherwise. (drome's
  FS-632)
- **Scenarios:** BS-62

#### FS-49 — `validate` refuses arguments it cannot judge by

`validate` refuses at the call, with an error result of the class `underspecified`, a `kind`
other than `chat` and `corpus`, no `kind`, a `separator` with the kind `chat`, a `separator`
holding a line ending, no `file`, and a `file` that is a list. Its text names the argument and
what it takes. It judges nothing, and the result holds no `result`. A `file` that names an
artifact the server does not hold is refused as part 1 says of any artifact.

- **Verify:** the client calls `validate` on a chat file with the kind `images`; with no kind;
  with the kind `chat` and the separator `---`; with the kind `corpus` and a separator holding a
  line ending; and with the kind `chat` and no file. Passes if each is a complete result, `isError`
  true, of the class `underspecified`, its text naming `kind`, `kind`, `separator`, `separator` and
  `file` in turn, and none holds a `result`; fails otherwise. (drome's FS-633, made a call's)
- **Scenarios:** BS-63

#### FS-50 — `academia validate` judges a file for a person

`academia validate --kind chat|corpus [--separator LINE] FILE`, in the image, judges FILE as the
tool `validate` does. Where the tool would answer `fail`, it prints the lines of its `why` to
standard output and exits 1; where it would answer `pass`, it prints nothing and exits 0. It
exits 3, with one line on standard error saying why, for no `--kind`, an unknown kind, a
`--separator` with the kind `chat`, an option it does not take, no FILE, and a FILE that cannot
be opened. It reads no file but FILE.

- **Verify:** in a container of the image, run it on FS-47's 10-line file and on that file
  without its bad lines, each with `--kind chat`; on FS-48's empty file with `--kind corpus`; with `--kind images`; with no FILE, the file
  `/run/drome/output` being written in the container with a bad example; and on a FILE that does
  not exist. Passes if the first prints the three lines the tool's `why` holds for that file and
  exits 1, the second prints nothing and exits 0, the third prints `not a text item` and exits 1,
  and the last three exit 3, each with a line on standard error naming `--kind`, FILE and the
  file in turn; fails otherwise. (drome's FS-630, FS-632 and FS-633, FILE now required)
- **Scenarios:** BS-64

### Decided in part 3

The owner's decisions are in [DESIGN.md](/DESIGN.md), "Decided". Settled at this part's writing,
by the session that wrote it, for the owner's approval with the rest:

- **No judge inside academia.** `answer` answers, and the caller judges; `--judge` does not carry
  over. A caller that judges with a program runs it itself (drome's FS-950).
- **The answers inline.** `answer` always answers `{"answers": [...]}` in its result, never as an
  artifact: T-17 allows both, and one form is simpler to test. A caller with very many long cases
  splits them.
- **The whole call or nothing.** A cases artifact with one bad line is refused whole, before the
  model loads (FS-44): a partial set of answers would be judged as if complete.
- **A case's messages are judged as `train` judges a message**, by role and content, but the last
  may be any role's (FS-44).
- **How the device is said.** In `_meta`, `academia/device`, not in `structuredContent`, which
  T-17 fixes (FS-45). The load line on standard error is how a test sees the model loaded once
  (FS-40).
- **Threads at an endpoint** are the processors the server may run on, since a server at an
  endpoint has no resources file (FS-45).
- **The CUDA image answers on the CPU alone**, as drome's area 7.12 left it, and refuses a GPU
  rather than answer on the CPU (FS-46). A server of the CUDA image started at an endpoint with a
  GPU as its device answers no case; its owner starts it with `--device cpu` to answer.
- **`validate`'s command takes FILE alone**, and exits 3 where FILE is missing: it read
  `/run/drome/output` before (FS-50).
- **How the completer's end is told** (FS-69): until `specs-v5` no test could bring it about, and
  it had no requirement; `test_end` does. Decided by the owner, 2026-12-01. Settled at its
  writing, for the owner's approval with the rest: only a context that the completer reports it
  cannot make is `capability`, and one killed as it makes it is `transient`; and a whole number
  has no exponent either (FS-44).

## Not carried over

- **`academia check --request` and `--broken`** (drome's FS-555, FS-579, FS-580): they judged
  drome Job manifests against a copy of drome's schema, and leave with it (DESIGN.md, "Decided",
  B (b)).
- **`academia check --judge`** (drome's FS-716, in part): judging is the caller's.
- **What a Check does with cases** (drome's FS-710 to FS-715): reading a Dataset with
  `drome-input`, `results.jsonl` and `answers.jsonl`, the `evaluation-only` label, adoption
  counted case by case, judges called through the gateway, a person judging. These are drome's.
- **A Check's run-time limit** (drome's FS-737) and **a Check's resources and memory questions**
  (drome's areas 7.11, 7.13, 7.16): drome sets them on the unit it starts; academia only reads the
  resources file (FS-45).
- **A Check that runs `academia validate`** (drome's FS-634): drome's.
- **`/run/drome/output` as `validate`'s default file** (drome's FS-630): academia reads no file
  under `/run/drome`.

## Part 4 — The image

academia runs in an image, in two variants, one for each GPU backend: `academia:<version>` for
Intel Arc, computing through `xpu`, and `academia:<version>-cuda` for NVIDIA, computing through
`cuda`. Both are built by `build.py` from this repository, with no image builder. This part says
what each image holds and what it does not, how it is built and named, which device a call is
given, and `academia probe` with the labels that name it.

Terms used here:

- **The image's files**: the files of its layers, read from the image without running it.
- **The resources file**: `/run/tool/resources.json` of a started server (T-13), as part 3 has it.
- **The CUDA image's scenarios** are tagged `@cuda-image`: they run where the CUDA image is built,
  at a release (METHOD.md, "Chosen", I). Those tagged `@gpu` need a real GPU and run on homelab's
  Arc; CI has none.

#### FS-51 — The image holds academia for Intel's GPUs

`academia:<version>` holds Ubuntu 24.04, academia under `/opt/academia/src` with the command
`academia` on its `PATH`, PyTorch's XPU build in `/opt/academia/venv`, Intel's GPU user space
(the Debian packages `libze1` and `libze-intel-gpu1`), llama.cpp's `convert_hf_to_gguf.py`,
`llama-quantize` and `llama-tokenize`, and academia's completer in two builds:
`academia-complete`, for the CPU, and `academia-complete-sycl`, which computes through SYCL.
Every shared library the SYCL build loads is in the image. No build tool is left in it.

- **Verify:** list the image's files and its package database, and in a container of the image
  given no GPU run `ldd` on `academia-complete-sycl` with `LD_LIBRARY_PATH` set to
  `/opt/academia/venv/lib`, the library path academia runs it with, and run it so on the tiny model's `model.gguf`. Passes if every file named is there; `libze1` and
  `libze-intel-gpu1` are installed and `cmake`, `g++` and any `intel-oneapi-*` package are not;
  `ldd` finds every library inside the image; and the SYCL build exits saying it finds no SYCL
  device; fails otherwise. (drome's FS-733, and the image of drome's area 7.4)
- **Scenarios:** BS-65

#### FS-52 — The CUDA image holds academia for NVIDIA's GPUs

`academia:<version>-cuda` holds what the image holds, with PyTorch's CUDA build and its runtime
wheels, among them the distribution `nvidia-cuda-runtime`, in place of the XPU build, and the
completer's CPU build alone. It holds no Intel GPU user space, no SYCL build, and no CUDA driver
library: `libcuda` is the host's, and its `LD_LIBRARY_PATH` is `/usr/lib/wsl/lib`, where a WSL
host's is bound. Its `ACADEMIA_BACKEND` is `cuda`.

- **Verify:** list the CUDA image's files, its package database and its config. Passes if
  `academia`, `academia-complete`, `convert_hf_to_gguf.py`, `llama-quantize` and `llama-tokenize`
  are there and `nvidia-cuda-runtime` is installed in `/opt/academia/venv`; no file named
  `academia-complete-sycl` or `libcuda.so*` is; neither `libze1` nor `libze-intel-gpu1` is
  installed; and the config's environment gives `LD_LIBRARY_PATH=/usr/lib/wsl/lib` and
  `ACADEMIA_BACKEND=cuda`; fails otherwise. (drome's FS-608 and FS-733)
- **Scenarios:** BS-66

#### FS-53 — The version is `pyproject.toml`'s

academia's version is the `version` of `pyproject.toml` at the commit it is built from.
`academia --version` prints `academia <version>` and exits 0, and `server/discover` names it as
the server's version. `build.py`, given no `--tag`, names the image by it (FS-54).

- **Verify:** read the version from `pyproject.toml`; run `academia --version` in a container of
  the image; ask a server `server/discover`. Passes if the command prints `academia <version>`
  and exits 0, and the server's version is the same; fails otherwise. (new)
- **Scenarios:** BS-67

#### FS-54 — `build.py` builds from this repository's root and names its image

`python3 build.py [--variant cuda] [--namespace NS] [--tag T] [--archive FILE] [--no-import]`,
run from this repository's root, builds the image from `Containerfile` at the root, or the CUDA
image from `cuda/Containerfile` with `--variant cuda`, with this repository as the build context.
It imports the image into containerd's namespace NS, `drome` where none is named, as
`academia:<T>`, `T` being `<version>` for the image and `<version>-cuda` for the CUDA image where
no `--tag` is given; a `--tag` is the whole tag, to which nothing is added. It writes the image's
digest as its last line. Run from a folder that holds no `Containerfile` and `pyproject.toml`, it
exits non-zero, naming the folder, and builds nothing.

- **Verify:** the image under test, its build's record ("Starting academia, with no drome"),
  and `build.py` run from the repository's `src` folder. Passes if `ACADEMIA_NAMESPACE` lists
  `ACADEMIA_IMAGE` with the digest on the last line of the build's output; of the images whose
  name begins `academia:`, and of the base image the Containerfile names, the namespace `drome`
  lists the same, with the same digests, as the record made before the build; and the run from
  `src` exits non-zero naming the folder; fails otherwise. Other images of `drome` are not
  compared: drome's own suite may add and remove them on the same machine meanwhile. (new;
  the record, and what is compared, for `specs-v2`)
- **Scenarios:** BS-68

#### FS-55 — `--archive` keeps the image, and `--no-import` imports nothing

With `--archive FILE`, `build.py` also writes the image as an OCI archive at FILE, which `ctr
images import` imports on another host as the same image. With `--no-import` it imports nothing
into any namespace.

- **Verify:** with `<ns>` the namespace `ACADEMIA_NAMESPACE` names and `<t>` the tag of
  `ACADEMIA_IMAGE`: `build.py --namespace <ns> --tag <t>-a --archive <file> --no-import`, then
  `ctr -n <ns>-a images import <file>`; the test removes the namespace's image at its end.
  Passes if no image `academia:<t>-a` is in `<ns>` after the build; `<file>` is an OCI archive
  whose index names that image; and its import into `<ns>-a` gives the digest the build wrote;
  fails otherwise. (new; `build.py`'s own options, carried over from drome's tree)
- **Scenarios:** BS-69

#### FS-56 — Each image's layers are zstd-compressed

Every layer of the image and of the CUDA image is stored as
`application/vnd.oci.image.layer.v1.tar+zstd`, and each config's `rootfs.diff_ids` are the
digests of those layers uncompressed.

- **Verify:** read each image's manifest and config from the namespace it was imported into.
  Passes if every layer's `mediaType` is `application/vnd.oci.image.layer.v1.tar+zstd` and each
  `diff_ids` entry is the SHA-256 of its layer decompressed; fails otherwise. (drome's FS-581)
- **Scenarios:** BS-70, BS-71

#### FS-57 — Each image is under 3 GiB as stored

The sizes of each image's layers, as stored, sum to less than 3,221,225,472 bytes.

- **Verify:** FS-56's manifests. Passes if the sum of each one's layers' `size` fields is below
  3,221,225,472; fails otherwise. A dependency that grows an image past it comes back to the
  owner. (drome's FS-582, now of the CUDA image too)
- **Scenarios:** BS-70, BS-71

#### FS-58 — Each image names its GPU backend and its probe

The image's config carries the labels `org.drome.gpu.backend` `xpu`, `org.drome.gpu.userspace`
`level-zero <v1>; compute-runtime <v2>`, `<v1>` and `<v2>` the versions of `libze1` and
`libze-intel-gpu1` in its own package database, and `org.drome.gpu.probe` `["academia",
"probe"]`, a JSON array as text. The CUDA image's carries `org.drome.gpu.backend` `cuda`,
`org.drome.gpu.userspace` `cuda-runtime <v>`, `<v>` the version of `nvidia-cuda-runtime` in its
`/opt/academia/venv`, and the same `org.drome.gpu.probe`. They carry no other label whose name
begins `org.drome.`.

- **Verify:** each image's config, its `/var/lib/dpkg/status`, and the CUDA image's
  `nvidia_cuda_runtime-*.dist-info/METADATA`. Passes if the labels hold those values, the
  versions equal those the image's own files give, and no other label begins `org.drome.`; fails
  otherwise. The names stay as they are until drome's TOOLS.md makes them a rule (DESIGN.md,
  "Where drome's names still show"). (drome's FS-590 and FS-608)
- **Scenarios:** BS-72, BS-73

#### FS-59 — Nothing of drome is inside

Neither image holds a file named `SCHEMA.yaml`, nor a program `drome-input`. No file of
academia's own, under `/opt/academia/src` and `/usr/local/bin/academia`, names `/run/drome`,
`drome-input` or `SCHEMA.yaml`, and academia reads no file under `/run/drome`. Its config sets no
environment variable whose name begins `DROME_`. What academia serves for drome, its template and
its skill (part 1), is not academia's own code and is not held to this.

- **Verify:** list each image's files; search the text of every file under `/opt/academia/src`
  and `/usr/local/bin/academia` for those three names; read each config's environment; and in a
  started server of the image whose container also holds `/run/drome/resources.json` listing a
  GPU, call `answer` with two cases of the tiny weights. Passes if no file is named `SCHEMA.yaml`
  or `drome-input`, the search finds none of the three names, no variable begins `DROME_`, and
  the call answers on `cpu`, its `academia/device` naming no GPU; fails otherwise. (new; DESIGN.md,
  "Decided", 4a)
- **Scenarios:** BS-74

#### FS-60 — What left with the move is gone

`academia check`, `academia append` and `academia corpus` are no commands: each exits 2 with
argparse's usage on standard error, naming the command as an invalid choice. `academia --help`
lists `serve`, `pack`, `validate` and `probe` and no other command. `tools/list` lists no tool
`corpus`, and a call of `corpus` is answered as a call of any tool the server does not have: the
JSON-RPC error `-32602`, naming `corpus` and the tools it has.

- **Verify:** in a container of the image, run `academia check --cases`, `academia append`,
  `academia corpus` and `academia --help`; and on a server, list the tools and call `corpus` with
  `{"kind": "text", "seeds": []}`. Passes if each of the three exits 2 naming its command as an
  invalid choice; the help names those four commands alone; the list holds no `corpus`; and the
  call is answered with the error `-32602` naming `corpus`; fails otherwise. (new; DESIGN.md,
  "Decided", B (b) and E)
- **Scenarios:** BS-75

#### FS-61 — `academia probe` proves the GPU against the CPU

`academia probe` exits 0 when PyTorch sees device 0 of the image's backend, `xpu` in the image and
`cuda` in the CUDA image, and a seeded 256 × 256 float32 product on it equals the CPU's within
0.001. Its last line on standard output is then a JSON object holding `device`, `name`, `torch`,
`maxDifference` and `facts`: `{"driver"}` for `xpu`, `{"driver", "capability"}` for `cuda`, each
a text or null. Otherwise it exits 1, prints nothing to standard output, and writes one line to
standard error beginning `academia probe:` and saying why: `no xpu device` or `no cuda device`
where the backend sees none. It needs no server, no file and no network.

- **Verify:** `academia probe` in a container of the image given no GPU, and in one of the CUDA
  image given none. Passes if each exits 1 with an empty standard output, its standard error
  saying `no xpu device` and `no cuda device` in turn; fails otherwise. On a real GPU only:
  `academia probe` in a container of the image given homelab's Arc exits 0, its last line a JSON
  object whose `device` is `xpu:0`, whose `maxDifference` is at most 0.001 and whose
  `facts.driver` is a text. (drome's FS-590, FS-605 and FS-607)
- **Scenarios:** BS-76, BS-77, BS-78

#### FS-62 — `--device` names a device of the image's backend

`academia serve --http` takes `--device`, `cpu` or `<backend>:<n>` of the image's backend: `xpu:0`
in the image, `cuda:0` in the CUDA image; which device a server takes without it is part 2's. The
server writes the device on its first line to standard error. A `--device` that names another
backend or no device, and a `--device` without `--http`, are refused at the start: the command
exits 2, naming `--device`, and serves nothing.

- **Verify:** in a container of the image given no GPU, start `academia serve --http` with no
  `--device`, then with `--device cuda:0`, `--device gpu` and `--device cpu` with no `--http`.
  Passes if the first serves, its first line naming the device `cpu`, and its `answer` gives the
  device `cpu`; and the other three exit 2, each naming `--device`, with nothing served; fails
  otherwise. (drome's FS-812, its server's side)
- **Scenarios:** BS-79

### Decided in part 4

The owner's decisions are in [DESIGN.md](/DESIGN.md), "Decided", and
[METHOD.md](/METHOD.md), "Chosen". Settled at this part's writing, by the session that wrote it,
for the owner's approval with the rest:

- **The CUDA image gains the completer's CPU build** (FS-52), so that `answer` loads the model
  once there too (part 3, FS-40); before the move it completed each case with `llama-simple`.
- **`--tag` is the whole tag** (FS-54): CI names the CUDA image `ci-<sha>-cuda` itself.
- **`build.py` writes the digest on its last line** (FS-54), so CI and a release read it from one
  place.
- **The 3 GiB bound holds for both images** (FS-57): it was the Arc image's alone, and the CUDA
  image is 2.7 GiB at 0.9.1.
- **No label `org.drome.` but the three** (FS-58), so that a drome reads nothing else of it.
- **`academia check` exits 2, argparse's usage error** (FS-60), as any command academia does not
  have: nothing is kept for what left (DESIGN.md, "Decided", E). The 3 it used to exit with was a
  Check's error, which academia no longer knows. A call of `corpus` is answered as any unknown
  tool is, with the JSON-RPC error that `academia serve` gives one.
- **`server/discover` names the version** (FS-53): a client can read which academia it calls.
- **The CUDA image's scenarios run at a release** (`@cuda-image`), since CI builds that image only
  then (METHOD.md, "Chosen", I).

## Not carried over

- **What drome does with the labels and the probe** (drome's FS-584 to FS-589, FS-602 to FS-606):
  reading the labels, a GPU's facts and backend, probing a pair once and refusing one that failed,
  binding library folders, probing a GPU with no facts after each start. These are drome's; the
  image only carries the labels and the probe (FS-58, FS-61).
- **The precision `train` and `pretrain` compute in** (drome's FS-609): part 2's, as training.
- **Memory on a shared host and a unit at its limit** (drome's areas 7.11 and 7.13): drome's. That
  `train` stops with the class `budget` before its memory limit is part 2's.
- **`/run/drome/resources.json`** (drome's FS-554, FS-734): a started server reads
  `/run/tool/resources.json` alone (part 2, part 3).
- **Which device a started server or a server trains on** (drome's FS-554, FS-812): part 2's,
  with the training it decides.
- **The image in containerd's namespace `drome` as drome's suite uses it** (drome's FS-581's
  Verify): CI builds into `academia-ci` and never touches `drome` (FS-54). Which image a drome
  runs is drome's pin, at a release (part 5).
- **`contents.txt`**, `build.py`'s record of what the kept layer holds, in its own cache: not in
  the image, and no requirement.

## Part 5 — The release

What a release is, and what it gives drome. Its scenarios are procedures the coordinating session
runs at a release, noted under `test/runs/`, as panorama's runs on the phone are: a release
cannot be made by a test. No feature file is generated for this part.

#### FS-63 — A release is a tag on main whose version is the build's

A tag `academia-v<version>` on a commit of `main` starts the release workflow, which fails,
building nothing, where `<version>` is not `pyproject.toml`'s version, not what `academia
--version` prints in the image it builds, or the commit is not on `main` (new).

- **Verify:** at a release, read the workflow's run; and push a tag `academia-v0.0.0` on main's
  head, whose `pyproject.toml` holds another version, then delete the tag. Passes if the
  release's run checked all three before building, and the second run failed at the version,
  building nothing; fails otherwise.
- **Scenarios:** BS-80

#### FS-64 — A release builds both images, and keeps them with their digests

The workflow builds the image and the CUDA image from the tagged commit, each as a `ctr` archive,
`academia-<version>.tar` and `academia-<version>-cuda.tar`, and keeps them as the run's artifact
with `SHA256SUMS`, the SHA-256 of each archive, and `DIGESTS`, each image's reference and its
manifest digest, one per line. It then makes the Gitea release `academia <version>` of the tag,
with the two archives, `SHA256SUMS` and `DIGESTS` as its files and both lists in its notes. It
then pushes both images to the registry, as `ghcr.io/juanpons/academia:<version>` and
`ghcr.io/juanpons/academia:<version>-cuda`, with the token kept as this repository's secret, and
reads each back with no account, so that the pull request of FS-65 names what anyone can pull. A
push that fails, or an image read back with another digest, ends the run there (new).

- **Verify:** at a release, download the release's files; check `SHA256SUMS`; import each archive
  into a fresh containerd namespace and read each image's digest; run `academia --version` in
  each; and read both images' digests from the registry with no account
  (`tools/registry_digest.py`). Passes if every sum matches, each digest, of the archives and of
  the registry, is the one `DIGESTS` and the notes give, and both images print `<version>`; fails
  otherwise.
- **Scenarios:** BS-81

#### FS-65 — A release opens the pull request that moves drome's pin

Once both images are kept and in the registry, the workflow opens a pull request in `gitea/drome`, as `drome-coder`
with the token kept as this repository's secret, from a branch `academia/<version>`, changing
only drome's `tools/academia.pin`: its lines `version=<version>`, `image=<reference>@<digest>`
and `registry=<address>` for the image, and the same with the prefix `cuda_` for the CUDA image,
each `<address>` the image's in the registry (FS-64). Its title is `academia
<version>`, and its description lists the release's notes. Where drome has no
`tools/academia.pin`, the workflow opens nothing and says so (new; OQ-79, D (a)).

- **Verify:** at the first release after drome holds `tools/academia.pin`, read the pull request
  the run opened. Passes if it is `drome-coder`'s, from `academia/<version>`, changes that file
  alone, and its values are the release's; and, at a release before drome holds the file, the
  run opened none and said why; fails otherwise. It merges as any pull request of drome's, on
  green and the owner's word.
- **Scenarios:** BS-82

### Decided in part 5

- **A public registry, in place of the release's files** (2026-12-22, changing choice J): once
  academia was published, drome's pin has to name what anyone can pull. The digest the pin names
  covers every byte, so no sum is needed beside it, and the registry's certificate is one every
  machine trusts. The Gitea release keeps the archives all the same.
- **The pin's lines are written here** for drome's batch 3 to adopt: what academia's release
  gives is academia's to say, and what drome reads of it is drome's.
