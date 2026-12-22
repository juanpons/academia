# academia — behaviour specs

**Status: approved by the owner, 2026-11-29, as `specs-v1` ("Approve, raise limit"). Approved
by the owner, 2026-11-29, as `specs-v2` ("Approve both"), from the first test session's
questions: BS-1, BS-68 and BS-69. Approved by the owner, 2026-11-29, as `specs-v3` ("Approve
specs-v3"): the skill alone, no scenario. Approved by the owner, 2026-11-29, as `specs-v4`
("Approve specs-v4"): FS-47 alone, no scenario. Approved by the owner, 2026-12-01, as
`specs-v5` ("Approve specs-v5"), from the review of the first build: BS-3, BS-9, BS-17 to BS-19, BS-21, BS-45, BS-47, BS-48 and
BS-55 change, as does BS-5, and BS-83 to BS-109 are new. Approved by the owner, 2026-12-01, as
`specs-v6` ("Refuse both"): part 2's Terms alone, no scenario. Approved by the owner, 2026-12-18, as `specs-v7` ("Approve specs-v7"):
the skill's text, and BS-110 new.** One scenario, `BS-n`, for each thing
[FUNCTIONAL-SPECS.md](FUNCTIONAL-SPECS.md) requires, in Gherkin. The feature files under
`test/features/` are generated from the blocks below and never edited by hand.

## How a scenario is written

- **Tags.** `@BS-n`, never reused; `@FS-n` for each requirement it tests; `@part-n` on the
  feature. `@gpu` marks a scenario only a real GPU can show: it is run on a host with one, by the
  coordinating session at a close, and noted under `test/runs/`; CI's runners have none, and
  skip it. `@cuda-image` marks one that needs the CUDA image, which CI builds only at a release:
  it is run the same way, at a close, with the CUDA image built by hand.
- **Outside only.** A step does what a client of academia can do: an MCP request, an artifact
  route, a command run in the image, a look at the folders it was given. No step imports
  academia's code.
- **One wording per step.** A step said once is said the same way everywhere.
- **Names.** "A server", "a started server", "the client", "the tiny model" and "the tiny
  weights" are FUNCTIONAL-SPECS.md's terms.

## Part 1 — The server

```gherkin
@part-1
Feature: The server

  Background:
    Given a server

  @BS-1 @FS-1
  Scenario Outline: academia serve keeps the tool specification
    When drome's tool check is run against <what>, <how>
    Then the check writes no "fail"
    And it writes "pass" for <rules>

    Examples:
      | what                            | how                                                                          | rules                                   |
      | the server                      | plainly                                                                      | T-1, T-2, T-3, T-4, T-14, T-15 and T-16 |
      | the server                      | calling "validate" with the kind "corpus" and its own artifact as "file"     | T-5, T-7, T-11 and T-12                 |
      | the server                      | calling "pretrain" for 4000 steps on a text in the server's folder           | T-6, T-8, T-9 and T-10                  |
      | the image, in its own namespace | starting "academia serve" itself                                             | T-13                                    |

  @BS-2 @FS-2
  Scenario: It lists academia's six tools, each with its arguments
    When the client lists the tools
    Then the tools are "train", "pretrain", "answer", "validate", "view" and "cancel", and no other
    And "train" requires "model" and "examples", with "rank" 16 and "max_seq_len" 2048 by default
    And "pretrain" requires "text" and one of "steps" and "tokens"
    And "answer" requires "weights" and "cases"
    And "validate" requires "file" and "kind"
    And "view" and "cancel" each require "run"

  @BS-3 @FS-3
  Scenario Outline: Arguments a tool does not take are refused at the call
    When <tool> is called with <arguments> by a client <of>
    Then the answer is a complete result with "isError" true and the class "underspecified"
    And its text names <named>
    And it holds no "run" and is no task
    And no training or answering process was started

    Examples:
      | tool       | arguments                  | of                                 | named                      |
      | "pretrain" | "max_seq_len" 64           | of the revision 2025-06-18         | "max_seq_len" and "seq_len" |
      | "train"    | "steps" "many"             | that declares no tasks             | "steps"                    |
      | "answer"   | "model" the tiny weights   | that declares tasks                | "model" and "weights"      |
      | "train"    | "examples" holding a list within a list | that declares tasks   | "examples"                 |
      | "pretrain" | "text" holding an empty list | that declares no tasks           | "text"                     |

  @BS-4 @FS-4
  Scenario Outline: A long run for a client with no tasks is answered with its key
    When "train" is called on the tiny model for 40 steps by a client <of> that declares no tasks
    Then within 10 seconds it is answered a complete result holding a "run", the state "working" and a "status"
    And the run is still working after the answer

    Examples:
      | of                         |
      | of the revision 2026-07-28 |
      | of the revision 2025-06-18 |

  @BS-5 @FS-5
  Scenario: view reads a run by its key
    Given a run of "train" on the tiny model for 40 steps, answered with its key
    When the run is viewed at once, and again once it has ended
    And a run of "train" one of whose examples is no chat example is viewed once it has ended
    And the key "no-such" is viewed
    Then the first view answers "working" with a status naming a step
    And the second answers "completed", its result naming the weights artifact
    And the third answers "failed" with an error holding a message, the class "upstream" and the complaint about that example's artifact
    And the last is an error result naming "no-such"

  @BS-6 @FS-6
  Scenario: cancel stops a run by its key, and the log says so
    Given a run of "train" on the tiny model for 4000 steps, answered with its key and working
    And a run of "train" on the tiny model for 4 steps that has completed
    When the working run is cancelled, viewed, and cancelled again
    And the completed run is cancelled
    Then the first cancel answers "cancelled", and the training process has ended within 10 seconds
    And the view answers "cancelled", and the second cancel answers "cancelled"
    And the cancel of the completed run answers "completed", and its result is still read by view
    And a line the server wrote to its standard error after the first cancel holds "cancelled" and the run's key
    And no line it wrote after the first cancel holds "transient"

  @BS-7 @FS-7
  Scenario: The same call while its run works starts no second run
    When "train" is called on the tiny model for 4000 steps, declaring no tasks
    And the same call is sent again while the run works
    And the run is cancelled, and the same call is sent a third time
    Then the second answer holds the first run's key
    And one training process ran before the cancel
    And the third answer holds another key

  @BS-8 @FS-8
  Scenario: At an endpoint, a file under --files stands for an artifact
    Given the server's folder holds a corpus file, the tiny model and two chat examples
    When "validate" is called with "kind" "corpus" and "file" the corpus file's path
    And "train" is called for 4 steps with "model" and "examples" as paths, declaring no tasks
    And the run is viewed once it has ended
    Then "validate" is answered as it is for the same file sent as an artifact
    And the view's result names the weights with a "path" under "out/" whose file's SHA-256 is the artifact's digest
    And the view's text holds that "path"
    And a GET of that artifact answers the same bytes

  @BS-9 @FS-9
  Scenario Outline: A path outside the folder, or with no folder, is refused
    Given <server>
    When "validate" is called with "kind" "corpus" and "file" the path <path>
    Then the answer is an error result of the class "underspecified" naming <named>
    And no file outside the server's folder was opened

    Examples:
      | server                                                   | path            | named           |
      | a server started with no "--files"                       | "corpus.txt"    | "--files"       |
      | a server                                                 | "/etc/hostname" | "/etc/hostname" |
      | a server                                                 | "../x"          | "../x"          |
      | a server whose folder holds "link", a link to a folder outside it | "link/x" | "link/x"   |
      | a server                                                 | "no-such.txt"   | "no-such.txt"   |

  @BS-10 @FS-9
  Scenario: --files without --http is refused at the start
    When "academia serve --files" is run on a fresh folder with no "--http"
    Then it exits with a status that is not 0, naming "--http"

  @BS-11 @FS-10
  Scenario: A client of the older revision is answered as one of the modern
    When a client of the revision 2025-06-18 initializes, lists the tools, calls "validate" with a chat file of one good example, and calls "train" on the tiny model for 40 steps
    Then the initialize is answered "2025-06-18"
    And the tools are "train", "pretrain", "answer", "validate", "view" and "cancel", and no other
    And "validate" answers "pass"
    And "train" is answered a complete result holding a "run", the state "working" and a "status"

  @BS-12 @FS-11
  Scenario: academia serves its template for drome
    When the client lists the resources and reads "drome://tool.yaml"
    Then the list holds "drome://tool.yaml" of type "application/yaml"
    And the text is byte for byte "specs/drome/tool.yaml"
    And its calls are "train", "pretrain", "answer", "validate", "view" and "cancel", each of class "reads"

  @BS-13 @FS-12
  Scenario: academia serves the skill drome-train-model
    When the client lists the resources and reads each under "skill://"
    Then the list is "drome://tool.yaml" and one resource for each file of "specs/drome/skills/drome-train-model"
    And "skill://drome-train-model/SKILL.md" is of type "text/markdown"
    And each text is byte for byte its file's

  @BS-14 @FS-13
  Scenario: The skill trains through academia's calls, and names nothing that left
    When the client reads every file of the skill "drome-train-model"
    Then a line holds "academia.answer" and "call"
    And a line holds "academia.validate"
    And a line holds "executes: append"
    And a line holds "academia.train"
    And no file holds "academia check", "academia append", "academia corpus" or "academia.corpus"

  @BS-110 @FS-72
  Scenario: The skill gives a session what a first training needs
    When the client reads every file of the skill "drome-train-model"
    Then a line holds "drome-input list"
    And a line holds "drome-input read"
    And a line holds "/run/drome/results.jsonl"
    And a line holds "drome-output answer"
    And a line holds "drome-call" and "drome_register"
    And a line holds "needs no `endpoint`"
    And a line holds "confirm the digest with `artifact`"
    And a line holds "deadlineSeconds: 86400"
    And a line holds "answer ahead"
    And a line holds "question expired"
    And no file holds "so both versions can be compared"

  @BS-83 @FS-3
  Scenario: A list of artifacts holds one list of them among its entries
    Given the tiny weights and 8 training examples, each an artifact
    When "train" is called for 8 steps with the first 3 examples as one list and the other 5 as entries of their own
    And "train" is called for 8 steps with the 8 examples as one list
    Then each result's "academia.json" gives "examples" as the 8 digests in their order, and "exampleCount" 8
    And the "inputSchema" of "train" accepts the "examples" of both calls
    And it refuses a list within a list within "examples", and an empty list within it

  @BS-84 @FS-4 @FS-42 @FS-71
  Scenario Outline: A run is answered before the files named by their paths are copied
    Given the server's folder holds the tiny weights, 8 training examples in one file, 3 cases in one file and a text file
    When <tool> is called with its inputs as paths and "test_copy_after" 40 by a client that declares <tasks>
    Then within 5 seconds it is answered <answer>
    And the run is still working after the answer

    Examples:
      | tool       | tasks    | answer                                                   |
      | "train"    | tasks    | a task                                                   |
      | "pretrain" | tasks    | a task                                                   |
      | "answer"   | tasks    | a task                                                   |
      | "train"    | no tasks | a complete result holding a "run" and the state "working" |
      | "pretrain" | no tasks | a complete result holding a "run" and the state "working" |
      | "answer"   | no tasks | a complete result holding a "run" and the state "working" |

  @BS-85 @FS-7 @FS-71
  Scenario: A file named by its path is compared by the path, and read when it is copied
    Given the server's folder holds the tiny weights, and "pairs.jsonl", a file of 8 training examples
    When "train" is called for 4 steps with both as paths and "test_copy_after" 10, declaring no tasks
    And "pairs.jsonl" is replaced with a file of 9 training examples, and the same call is sent again while the run works
    And the run is viewed once it has ended
    Then both calls are answered the same run's key
    And the view's result has an "academia.json" that gives "exampleCount" 9

  @BS-86 @FS-71
  Scenario Outline: A file that cannot be copied ends the run with an error naming its path
    Given <server>, whose folder holds "late.jsonl", <file>
    When "train" is called with the tiny weights sent as an artifact, "examples" as the path "late.jsonl" and "test_copy_after" 5, declaring tasks, and <meanwhile> before it is copied
    Then the call is answered a task
    And the task ends with an error of the class "<class>" naming "late.jsonl"
    And no file outside the server's folder was opened

    Examples:
      | server                                                        | file                          | meanwhile                                            | class          |
      | a server                                                      | a file of 8 training examples | it is deleted                                        | capability     |
      | a server                                                      | a file of 8 training examples | it is replaced by a link to a file outside the folder | underspecified |
      | a server whose "--state" folder is a filesystem of 64 MiB     | a file of 100 MiB             | nothing is changed                                   | transient      |

  @BS-87 @FS-8
  Scenario: A file under out/ is a copy of its artifact
    Given the server's folder holds the tiny model and two chat examples
    When "train" is called for 4 steps with "model" and "examples" as paths, declaring no tasks, and viewed once it has ended
    And one byte of the file at the result's "path" is changed in place
    Then a GET of that artifact answers the bytes of its digest
    When the same call is made again, 5 times at most, until its result names the same artifact and "path"
    Then the file there has the artifact's SHA-256
    When that file is replaced with a hard link to the server's own file of the artifact in its "--state" folder
    And the same call is made again, 5 times at most, until its result names the same artifact and "path"
    Then the file there has the artifact's SHA-256, and is a file of its own, apart from the server's
    When the same call is made on a server whose folder holds a file named "out", and viewed once it has ended
    Then the view answers "completed", its result naming the weights with no "path"
    And that server's standard error names "out"

  @BS-108 @FS-3
  Scenario: An empty list of examples is refused, and pretrain reads each item once
    Given the tiny weights and 4 text items, each an artifact
    When "train" is called with the weights and an empty list of "examples"
    And "pretrain" is called for 2 steps with the 4 items, and again with them in another order, one of them twice and within a list
    Then "train" is answered an error result of the class "capability", its reason holding "no training examples"
    And both results of "pretrain" have an "academia.json" that gives the same "items", each item once, in the order of their digests

  @BS-109 @FS-9
  Scenario Outline: A path that is refused starts no run
    Given <server>
    And the tiny weights
    When <tool> is called with the path <path> and its other inputs good, by a client that declares tasks
    Then the answer is a complete result with "isError" true and the class "underspecified"
    And its text names <named>
    And it holds no "run" and is no task
    And no file outside the server's folder was opened

    Examples:
      | server                                                   | tool                    | path            | named           |
      | a server started with no "--files"                       | "train", in "examples", | "corpus.txt"    | "--files"       |
      | a server                                                 | "train", in "examples", | "/etc/hostname" | "/etc/hostname" |
      | a server                                                 | "train", in "examples", | "../x"          | "../x"          |
      | a server whose folder holds "link", a link to a folder outside it | "train", in "examples", | "link/x" | "link/x"   |
      | a server                                                 | "train", in "examples", | "no-such.txt"   | "no-such.txt"   |
      | a server                                                 | "pretrain", in "text",  | "no-such.txt"   | "no-such.txt"   |
      | a server                                                 | "answer", in "cases",   | "no-such.txt"   | "no-such.txt"   |
```

## Part 2 — Training

```gherkin
@part-2
Feature: Training

  Background:
    Given "tiny", the tiny weights
    And "pairs", 8 training examples for the tiny model of different lengths, none above 512 tokens, each an artifact of one JSON document
    And "text4", 4 text items, each an artifact
    And "the fine-tune" is a call of "train" with the model "tiny", the examples "pairs", 20 steps, rank 8, seed 7, a learning rate of 0.01 and the device "cpu"
    And "the pretraining" is a call of "pretrain" with the text "text4", 50 steps, 2 layers, hidden size 64, 4 heads, a vocabulary of 512, a batch of 4 windows of 128 tokens, seed 7, a learning rate of 0.01 and the device "cpu"

  @BS-15 @FS-14
  Scenario Outline: academia pack makes a weights artifact from a model's files
    When "academia pack" is run on the files of the tiny model <option>
    Then it exits 0
    And the tar it writes holds "hf/config.json", "hf/model.safetensors", "hf/tokenizer.json", "model.gguf" and "academia.json"
    And its "academia.json" gives exactly "academia" as the version "academia --version" prints, "made" as "pack", "base" as null and "ggufType" as "<type>"
    And the image's llama.cpp loads its "model.gguf" and completes 1 token

    Examples:
      | option                  | type |
      | with no "--gguf-type"   | q8_0 |
      | with "--gguf-type F16"  | f16  |

  @BS-16 @FS-15
  Scenario Outline: academia pack refuses a model it cannot pack
    Given the files of the tiny model with <removed> removed
    When "academia pack" is run on them
    Then it exits 1, its standard error naming "<named>"
    And no file is written where the tar was to be

    Examples:
      | removed                 | named         |
      | "config.json"           | config.json   |
      | "model.safetensors"     | safetensors   |
      | its chat template       | chat template |

  @BS-17 @FS-16
  Scenario Outline: train answers the model it trained
    When the fine-tune is called on a server <gguf>
    Then the result names at "weights" a weights artifact whose "academia.json" equals the result's "academia"
    And its "academia.json" gives "made" as "train", "base" as the digest of "tiny", "examples" as the digests of "pairs", "exampleCount" 8, "sequenceCount" 8, rank 8, alpha 16, the targets, seed 7, a learning rate of 0.01, 20 steps and the device "cpu"
    And its "academia.json" gives "ggufType" as "<type>"
    And its last loss is below its first
    And its "hf/" holds no "adapter_config.json" or "adapter_model.safetensors", and a "model.safetensors" that differs from that of "tiny"
    And the image's llama.cpp loads its "model.gguf" and completes 1 token

    Examples:
      | gguf                       | type |
      | with no "gguf_type"        | q8_0 |
      | with "gguf_type" "f16"     | f16  |

  @BS-18 @FS-17
  Scenario Outline: An input train cannot read is complained of, before any step
    Given a started server with an empty "/state"
    When "train" is called on it for 20 steps with a checkpoint every 5, a "max_seq_len" of 512 and the device "cpu", <inputs>
    Then the answer is a complaint naming the digest of "bad", its reason holding <reason>
    And no status of the run names a step
    And nothing is written under "/out"
    And "/state" is empty

    Examples:
      | inputs                                                                       | reason                |
      | the model "tiny" and the examples "pairs" and "bad", whose last message is from "user" | "user"       |
      | the model "tiny" and the examples "pairs" and "bad", which holds no message from "user" | "user"     |
      | the model "tiny" and the examples "pairs" and "bad", an example whose one sequence is of 600 tokens | "600" and "512"      |
      | the model "bad", a text item, and the examples "pairs"                        | "weights artifact"   |

  @BS-19 @FS-18
  Scenario: An artifact of JSON Lines holds one example per line
    Given "lines", one artifact of 8 training examples, one per line
    When "train" is called on a server with the model "tiny", the examples "lines", 20 steps and the device "cpu"
    Then the result names at "weights" a weights artifact
    And its "academia.json" gives "examples" as the digest of "lines" alone, "exampleCount" 8, "sequenceCount" 8 and "epochs" 2.5

  @BS-20 @FS-17 @FS-18
  Scenario: A line of JSON Lines that is not a training example is complained of
    Given "lines", one artifact of 8 training examples, one per line, its line 3 ending with a message from "user"
    When "train" is called on a server with the model "tiny", the examples "lines", 20 steps and the device "cpu"
    Then the answer is a complaint naming the digest of "lines", its reason holding "line 3"
    And the result names no weights

  @BS-21 @FS-19
  Scenario: train lays a chat out with thinking off
    Given "thinking", the tiny model packed with a chat template that opens an answer with a thinking tag unless thinking is off
    And "one", one training example of one answer
    When "train" is called on a server with the model "thinking", the examples "one", "trial" 1 and the device "cpu"
    Then the report's one step has as many tokens as Transformers gives the prompt of "one" and what follows it, each on its own, with "thinking"'s template and thinking off
    And fewer than it gives them with thinking on

  @BS-22 @FS-20
  Scenario: train lays an example out as its template allows
    Given "strict", the tiny model packed with a chat template that raises when a conversation has no user message
    And "sys", 8 training examples, each beginning with a system message
    When "train" is called on a server with the model "strict", the examples "sys", 2 steps and the device "cpu"
    Then the result names at "weights" a weights artifact

  @BS-23 @FS-21
  Scenario Outline: academia keeps its scratch files where there is room for them
    Given "padded", the tiny weights padded past 100 MiB with a file academia pack keeps under "hf/"
    And a started server whose "/tmp" holds 64 MiB, <room>
    When "train" is called on it with the model "padded", the examples "pairs", 2 steps and the device "cpu"
    Then the result names at "weights" a weights artifact

    Examples:
      | room                                                                     |
      | with a writable "/work" of 1 GiB                                         |
      | with no "/work", and "ACADEMIA_WORK" naming a writable folder of 1 GiB   |

  @BS-24 @FS-22
  Scenario Outline: With no GPU, a started server trains on the CPU when asked to
    Given a started server whose "/run/tool/resources.json" lists no GPU
    When <call> is called on it
    Then the result names at "weights" a weights artifact
    And its "academia.json" gives the device "cpu"

    Examples:
      | call              |
      | the fine-tune     |
      | the pretraining   |

  @BS-25 @FS-22
  Scenario Outline: A started server refuses a device it cannot train on, and says why
    Given a started server whose "/run/tool/resources.json" lists <gpus>
    When <call> is called on it <device>
    Then the answer is an error with the class "capability", its reason naming <named>
    And the result names no weights

    Examples:
      | gpus                         | call             | device                  | named                |
      | no GPU                       | the fine-tune    | with no device          | "no GPU" and "cpu"   |
      | no GPU                       | the pretraining  | with no device          | "no GPU" and "cpu"   |
      | one GPU of the kind "test-gpu" | the fine-tune  | with no device          | "test-gpu"           |
      | one GPU of the kind "test-gpu" | the pretraining | with no device         | "test-gpu"           |
      | two GPUs                     | the fine-tune    | with no device          | "2 GPUs"             |
      | one GPU of the kind "test-gpu" | the fine-tune  | with the device "cpu"   | "cpu"                |

  @BS-26 @FS-22 @FS-24 @FS-33 @gpu
  Scenario Outline: On the host's Arc, a started server trains on it and frees its cache
    Given a started server given the host's Arc GPU, listed in its "/run/tool/resources.json"
    When <call> is called on it with no device
    Then the run's first status is "starting on xpu:0"
    And the result names at "weights" a weights artifact
    And its "academia.json" gives the device "xpu:0" and "cacheFreed" <steps>

    Examples:
      | call             | steps |
      | the fine-tune    | 20    |
      | the pretraining  | 50    |

  @BS-27 @FS-23
  Scenario Outline: At an endpoint, academia's device is its server's
    Given a server started <server>
    When the fine-tune is called on it <device>
    Then <outcome>

    Examples:
      | server                                                   | device                  | outcome                                                                                        |
      | with "--device cpu"                                      | with the device "xpu:0" | the answer is an error with the class "capability", naming "cpu" and "xpu:0"                   |
      | with "--device cpu"                                      | with no device          | the weights' "academia.json" gives the device "cpu"                                            |
      | with no "--device", on a host with no GPU of the image's backend | with no device  | the run's first status is "starting on cpu", and the weights' "academia.json" gives "cpu"      |

  @BS-28 @FS-23 @gpu
  Scenario: At an endpoint on a host with an Arc, academia takes the GPU
    Given a server started with no "--device", on a host with an Arc GPU it is given
    When the fine-tune is called on it with no device
    Then the run's first status is "starting on xpu:0"
    And the weights' "academia.json" gives the device "xpu:0"

  @BS-29 @FS-24
  Scenario: A run's status says its device, then its step
    When "train" is called on a server with the model "tiny", the examples "pairs", 40 steps, a checkpoint every 10 and the device "cpu"
    And the client asks "tasks/get" until the task has ended
    Then the first status is "starting on cpu"
    And the statuses name the steps 10, 20 and 30 of 40, in that order, before the task's status is "completed"

  @BS-30 @FS-25
  Scenario: train resumes from its checkpoint
    Given the fine-tune with a checkpoint every 5 and "test_exit_after_step" 12 was called on a server, and was answered an error with the class "transient"
    When the same call is made on that server again
    Then the weights' "academia.json" gives 20 steps, "resumedFrom" 10 and "checkpointDiscarded" null

  @BS-31 @FS-25
  Scenario: A checkpoint is resumed whatever the checkpoint interval
    Given the fine-tune with a checkpoint every 5 and "test_exit_after_step" 12 was called on a server, and was answered an error with the class "transient"
    When the fine-tune is called on that server again with a checkpoint every 2
    Then the weights' "academia.json" gives 20 steps, "resumedFrom" 10 and "checkpointDiscarded" null

  @BS-32 @FS-25
  Scenario: A checkpoint made with other options is discarded
    Given the fine-tune with a checkpoint every 5 and "test_exit_after_step" 12 was called on a server, and was answered an error with the class "transient"
    When the fine-tune is called on that server again with a checkpoint every 5 and rank 4
    Then the weights' "academia.json" gives 20 steps, "resumedFrom" null and "checkpointDiscarded" "rank"

  @BS-33 @FS-25
  Scenario: A started server keeps its checkpoint in /state, and a run that ends well leaves none
    Given a started server with an empty "/state"
    When the fine-tune with a checkpoint every 5 and "test_exit_after_step" 12 is called on it
    Then the answer is an error with the class "transient"
    And "/state" holds a file
    When the same call is made on a started server with that "/state"
    Then the weights' "academia.json" gives 20 steps and "resumedFrom" 10
    And "/state" is empty

  @BS-34 @FS-26
  Scenario: pretrain answers a model learnt from text alone
    When the pretraining is called on a server
    Then the result names at "weights" a weights artifact whose "academia.json" equals the result's "academia"
    And its "academia.json" gives "made" as "pretrain", "base" as null, "items" as the digests of "text4", 2 layers, hidden size 64, 4 heads, a vocabulary of 512, seed 7, a learning rate of 0.01 and 50 steps
    And its "academia.json" gives the device "cpu", "ggufType" as "q8_0" and 25600 tokens
    And its "parameters" equals the count of the parameters in its "hf/model.safetensors"
    And its "hf/tokenizer.json" is a BPE of 512 tokens
    And its last loss is below its first
    And the image's llama.cpp loads its "model.gguf" and completes 1 token

  @BS-35 @FS-26
  Scenario: A pretrained model's vocabulary is the size its tokenizer reached
    When the pretraining is called on a server with a vocabulary of 65536
    Then its "hf/tokenizer.json" is a BPE of fewer than 65536 tokens
    And its "academia.json" gives "vocabAsked" as 65536, and "shape.vocab" equal to the tokenizer's size
    And the embedding in its "hf/model.safetensors" has as many rows as the tokenizer has tokens
    And the image's llama.cpp loads its "model.gguf" and completes 1 token

  @BS-36 @FS-27
  Scenario Outline: The GGUF tokenizes as the model's own tokenizer
    Given the weights the pretraining answered on a server
    When <text> is tokenized by the image's llama.cpp from their "model.gguf" and by Transformers from their "hf/"
    Then the two give the same token ids, neither adding a start-of-text token

    Examples:
      | text                                                     |
      | the first item of "text4"                                |
      | a line of English prose                                  |
      | the string of 64 printable characters drawn from seed 7  |

  @BS-37 @FS-28
  Scenario: A pretrained model is a base train takes
    Given "pt", the weights the pretraining answered on a server
    When "train" is called on that server with the model "pt", the examples "pairs", 2 steps and the device "cpu"
    Then the result names at "weights" a weights artifact
    And its "academia.json" gives "made" as "train" and "base" as the digest of "pt"

  @BS-38 @FS-29
  Scenario Outline: pretrain reads no weights, and needs text and a shape
    When the pretraining is called on a server <changed>
    Then the answer is an error with the class "capability", its reason naming <named>
    And the result names no weights

    Examples:
      | changed                                   | named                    |
      | with the text "text4" and "tiny"          | the digest of "tiny"     |
      | with the text an empty list               | "no text"                |
      | with 5 heads                              | "hidden" and "heads"     |

  @BS-39 @FS-30
  Scenario Outline: An item that is not text is complained of, before the tokenizer
    Given a started server with an empty "/state"
    And "bad", an item <fault>
    When the pretraining is called on it with the text "text4" and "bad", and a checkpoint every 10
    Then the answer is a complaint naming the digest of "bad", its reason holding "<reason>"
    And no status of the run names a step
    And "/state" is empty

    Examples:
      | fault                  | reason |
      | of invalid UTF-8 bytes | UTF-8  |
      | that is empty          | empty  |

  @BS-40 @FS-31
  Scenario: pretrain resumes from its checkpoint, with its tokenizer
    Given the pretraining with a checkpoint every 10 and "test_exit_after_step" 25 was called on a server, and was answered an error with the class "transient"
    When the same call is made on that server again
    Then the weights' "academia.json" gives 50 steps, "resumedFrom" 20 and "tokenizerFrom" "checkpoint"

  @BS-41 @FS-31
  Scenario: A pretraining checkpoint made with another shape is discarded
    Given the pretraining with a checkpoint every 10 and "test_exit_after_step" 25 was called on a server, and was answered an error with the class "transient"
    When the pretraining is called on that server again with a checkpoint every 10 and hidden size 32
    Then the weights' "academia.json" gives 50 steps, "resumedFrom" null, "tokenizerFrom" "items" and "checkpointDiscarded" "hidden"

  @BS-42 @FS-32
  Scenario Outline: pretrain reads an item as the documents a separator line divides
    Given "stream", one item of 3 documents, each after a line "---"
    When the pretraining is called on a server with the text "stream", 2 steps and <option>
    Then its "academia.json" gives "separator" as <separator>, "documents" as <documents> and "endOfText" as <documents>

    Examples:
      | option                  | separator | documents |
      | "separator" "---"       | "---"     | 3         |
      | no "separator"          | null      | 1         |

  @BS-43 @FS-32
  Scenario: pretrain holds no item whole
    Given a started server limited to 2048 MiB of memory
    And "big", one item of 32 MiB of documents, each after a line "---"
    When the pretraining is called on it with the text "big", 2 steps and "separator" "---"
    Then the result names at "weights" a weights artifact

  @BS-44 @FS-33
  Scenario Outline: On the CPU, training frees no cache
    When <call> is called on a server
    Then the weights' "academia.json" gives "cacheFreed" 0

    Examples:
      | call             |
      | the fine-tune    |
      | the pretraining  |

  @BS-45 @FS-34
  Scenario: A step that does not finish ends the run with a reason
    Given a started server with an empty "/state"
    And "one", one training example of one answer
    When "train" is called on it with the model "tiny", the examples "one", 20 steps, a checkpoint every 2, "step_timeout" 5, the device "cpu" and "test_stall_at_step" 3
    Then within 60 seconds the answer is an error with the class "capability", its reason naming step 3, the tokens of the sequence of "one" and 5 s
    And the result names no weights
    And no training process is left in the container
    When the same call without "test_stall_at_step" is made on a started server with that "/state"
    Then the weights' "academia.json" gives "resumedFrom" 2

  @BS-46 @FS-35
  Scenario: train ends with a reason before its memory limit
    Given a started server limited to 2 GiB of memory, with an empty "/state"
    When the fine-tune is called on it with a checkpoint every 2 and "test_held_mib" "5:1900"
    Then the answer is an error with the class "budget", its reason beginning "memory" and naming 1900, 2048 and step 5
    And the result names no weights
    When the fine-tune with a checkpoint every 2 is called on a started server with that "/state" and that limit
    Then the weights' "academia.json" gives 20 steps and "resumedFrom" 4

  @BS-47 @FS-36
  Scenario: A trial run measures a run before it is made
    Given a started server limited to 4 GiB of memory, with an empty "/state"
    When "train" is called on it with the model "tiny", the examples "pairs", "trial" 3, rank 8, seed 7 and the device "cpu"
    Then the result names at "report" one JSON document, and no "weights"
    And the report gives 3 steps, their tokens those of the 3 longest sequences of "pairs", longest first, each with "learnt" above 0 and below its tokens, and seconds above 0
    And it gives "stepSeconds.longest", "stepSeconds.mean" and "saveSeconds", each above 0
    And it gives "memory.limitMiB" 4096 and "memory.peakMiB" above 0 and at most 4096
    And it gives the device "cpu" and a precision
    And "/state" is empty

  @BS-48 @FS-37
  Scenario Outline: A trial run lists every sequence over the length limit, where a run is refused
    Given "long", two training examples whose one sequence is of 600 and of 700 tokens, each an artifact
    When "train" is called on a server with the model "tiny", the examples "pairs" and "long", a "max_seq_len" of 512, the device "cpu" and <trial>
    Then <outcome>

    Examples:
      | trial          | outcome                                                                                                                                    |
      | "trial" 3      | the report lists under "overLimit" exactly the two of "long", with their digests, "line" null, the "message" of their answers and 600 and 700 tokens, and no step has more than 512 tokens |
      | no "trial"     | the answer is a complaint whose reason holds "512"                                                                                        |

  @BS-49 @FS-38
  Scenario Outline: A GGUF academia writes declares the layers it holds
    When <call> is called on a server
    Then the "model.gguf" of its weights holds a tensor of every layer below its block count, and of none at or above it
    And it has no "nextn_predict_layers"
    And the weights' "academia.json" gives "ggufLayers" equal to that block count, 2

    Examples:
      | call             |
      | the fine-tune    |
      | the pretraining  |

  @BS-50 @FS-39
  Scenario: A GGUF that declares a layer it does not hold fails the run
    When the fine-tune is called on a server with "test_gguf_extra_layer" true
    Then the answer is an error with the class "capability", its reason naming 3 layers and layer 2
    And the result names no weights

  @BS-88 @FS-5 @FS-66
  Scenario Outline: A failure of academia's own is transient
    Given a server, and a chat file of one good example
    When <call> is called on that server with "test_end" "<end>"<then>
    Then it ends with an error of the class "transient", its text holding "<holds>"
    And the server's standard error <stderr>
    And "validate" of that file on that server answers "pass"

    Examples:
      | call                                      | end             | then                                                  | holds                             | stderr            |
      | the fine-tune                             | server:error    |                                                       | inside academia                   | holds a traceback |
      | the fine-tune                             | training:killed |                                                       | the training process              | is read           |
      | the pretraining                           | server:error    |                                                       | inside academia                   | holds a traceback |
      | the pretraining                           | training:killed |                                                       | the training process              | is read           |
      | "answer" with "tiny" and 3 cases          | server:error    |                                                       | inside academia                   | holds a traceback |
      | "answer" with "tiny" and 3 cases          | layout:killed   |                                                       | the process that lays the cases out | is read         |
      | "validate" of that file                   | server:error    |                                                       | inside academia                   | holds a traceback |
      | the fine-tune                             | server:error    | , declaring no tasks, and is viewed once it has ended | inside academia                   | holds a traceback |

  @BS-89 @FS-68
  Scenario Outline: A process killed at its container's memory limit ends the call budget
    Given a started server given no GPU and limited to 2 GiB of memory, with no swap
    And a chat file of one good example
    When <call> is called on it with "test_end" "<end>"
    Then it ends with an error of the class "budget", its reason beginning "memory" and naming "<process>" and 2048
    And the result names no weights and holds no "answers"
    And "validate" of that file on that server answers "pass"

    Examples:
      | call                                      | end                      | process                             |
      | the fine-tune                             | training:memory          | the training process                |
      | the pretraining                           | training:memory          | the training process                |
      | the fine-tune                             | converter:memory         | the converter                       |
      | the fine-tune with "gguf_type" "q4_k_m"   | quantizer:memory         | the quantizer                       |
      | "answer" with "tiny" and 3 cases          | layout:memory            | the process that lays the cases out |
      | "answer" with "tiny" and 3 cases          | completer-loading:memory | the completer                       |
      | "answer" with "tiny" and 3 cases          | completer-answer:memory  | the completer                       |

  @BS-90 @FS-68
  Scenario Outline: A converter that ends otherwise is told apart by how
    When <call> is called on a server with "test_end" "<end>"
    Then the answer is an error with the class "<class>"
    And the result names no weights

    Examples:
      | call                                      | end              | class      |
      | the fine-tune                             | converter:killed | transient  |
      | the fine-tune with "gguf_type" "q4_k_m"   | quantizer:killed | transient  |
      | the fine-tune                             | converter:error  | capability |
      | the fine-tune with "gguf_type" "q4_k_m"   | quantizer:error  | capability |

  @BS-91 @FS-70
  Scenario: A server that starts removes what a killed one left, and nothing whole
    Given "shared", a "--state", a "--files" and an "ACADEMIA_WORK" folder, each fresh, for servers started in turn
    And a first server of "shared", on which the fine-tune has ended well
    And on it the fine-tune with rank 4, a checkpoint every 2, "step_timeout" 0 and "test_stall_at_step" 5 is stalled at step 5
    And half the bytes of an artifact have been sent to it by a PUT, and its partial file is there
    And every whole artifact, file under "out/" and checkpoint of "shared" is noted
    When every process of the first server is killed with SIGKILL
    Then "shared" holds a scratch folder and a partial artifact of the first server's
    When a second server of "shared" is started
    Then once it answers requests no temporary file or folder of the first server's is left in "shared", nor its lock's file
    And everything noted is byte for byte as it was
    When the fine-tune with rank 4 and a checkpoint every 2 is called on the second server
    Then the weights' "academia.json" gives 20 steps and "resumedFrom" 4

  @BS-92 @FS-70
  Scenario: A server that starts removes nothing of a running one
    Given "shared", a "--state", a "--files" and an "ACADEMIA_WORK" folder, each fresh, for servers started in turn
    And a first server of "shared", on which "train" with the model "tiny", the examples "pairs" and the device "cpu" is working on 4000 steps
    And on it the fine-tune with rank 4, a checkpoint every 2, "step_timeout" 0 and "test_stall_at_step" 5 is stalled at step 5
    And half the bytes of an artifact have been sent to it by a PUT, and its partial file is there
    When a second server of "shared" is started and answers requests
    Then the run of 4000 steps is still working
    And the stalled run's scratch folder is still there
    When the rest of those bytes are sent
    Then the PUT is answered 204
    And the run of 4000 steps ends well, its result naming a weights artifact

  @BS-93 @FS-70
  Scenario: What a process that outlives its server uses is kept until it ends
    Given "shared", a "--state", a "--files" and an "ACADEMIA_WORK" folder, each fresh, for servers started in turn
    And a first server of "shared", run under another process that is its container's first and outlives it, on which the fine-tune with a checkpoint every 2, "step_timeout" 0 and "test_stall_at_step" 3 is stalled at step 3
    When the first server's own process alone is killed with SIGKILL, its training process going on
    And a second server of "shared" is started and answers requests
    Then the stalled run's scratch folder is still there
    When that training process is killed with SIGKILL
    And a third server of "shared" is started and answers requests
    Then the stalled run's scratch folder is gone

  @BS-94 @FS-70
  Scenario: The temporary state of a killed server with no --state goes whole
    Given a server started with no "--state", in a temporary directory that another will share, and serving
    When every process of it is killed with SIGKILL
    Then its temporary state folder is there
    When another server with no "--state" is started in that temporary directory and answers requests
    Then the killed server's temporary state folder is gone

  @BS-95 @FS-70
  Scenario: What a killed academia pack left goes at a server's start
    Given the files of the tiny model padded past 100 MiB with a file academia pack keeps under "hf/"
    And "academia pack" is run on them with a fresh "ACADEMIA_WORK", and killed with SIGKILL once its scratch folder is there
    When a server is started with that "ACADEMIA_WORK" and answers requests
    Then that scratch folder is gone

  @BS-96 @FS-70
  Scenario: What cannot be removed is named, and the server starts
    Given the scratch folder that a killed server left in its "ACADEMIA_WORK" with a run stalled
    When a server is started with that "ACADEMIA_WORK", a folder within that scratch folder being a mount point in its container
    Then the server answers requests
    And its standard error names that folder
    When another server is started with that "ACADEMIA_WORK" and no such mount, and answers requests
    Then that scratch folder is gone

  @BS-97 @FS-70
  Scenario: A started server removes what a killed one left in its folders
    Given a started server given two fresh folders as its "/state" and "/work", on which the fine-tune with a checkpoint every 2, "step_timeout" 0 and "test_stall_at_step" 3 is stalled at step 3
    And its "/state/checkpoint.tar" is noted
    When every process of it is killed with SIGKILL
    Then its "/work" holds a scratch folder
    When another started server given those folders answers requests
    Then no temporary file or folder of the first's is left in them
    And "/state/checkpoint.tar" is byte for byte as it was

  @BS-98 @FS-17 @FS-43
  Scenario Outline: A chat template that cannot be used is the weights' fault
    Given "bare", the tiny weights <template>
    When <call> is called on a server
    Then the answer is a complaint naming the digest of "bare", its reason holding "chat template"
    And the result names no weights and holds no "answers"
    And the server's standard error holds no line "academia answer: model.gguf loaded"
    And no status of the run names a step

    Examples:
      | template                                                | call                                                                                   |
      | with their chat template taken out                      | "train" with the model "bare", the examples "pairs", 2 steps and the device "cpu"      |
      | with a chat template that does not parse in its place   | "train" with the model "bare", the examples "pairs", 2 steps and the device "cpu"      |
      | with their chat template taken out                      | "answer" with the weights "bare" and 3 cases                                           |
      | with a chat template that does not parse in its place   | "answer" with the weights "bare" and 3 cases                                           |

  @BS-99 @FS-19 @FS-36 @FS-67
  Scenario: Each answer of an example is a sequence of its own, after its own prompt
    Given "turns", the tiny model packed with a chat template that writes an empty thinking block before each answer after the last user message, as it does where it is asked for an answer with thinking off, and none before any earlier answer
    And "chat", one training example of a system message and three turns of a user message and an answer, each turn longer than the one before
    When "train" is called on a server with the model "turns", the examples "chat", "trial" 5 and the device "cpu"
    Then the report gives 3 steps, for the third, the second and the first answer of "chat" in that order
    And each step's tokens are as many as Transformers gives the answer's prompt and what follows it, each on its own, with "turns"'s template and thinking off
    And each step's "learnt" is as many as it gives what follows the prompt

  @BS-100 @FS-16 @FS-18 @FS-67
  Scenario Outline: Steps and epochs count sequences
    Given "chats", one artifact of JSON Lines of two training examples, of three answers and of one
    When "train" is called on a server with the model "tiny", the examples "chats", <length> and the device "cpu"
    Then the weights' "academia.json" gives "exampleCount" 2, "sequenceCount" 4, <steps> steps and "epochs" <epochs>

    Examples:
      | length   | steps | epochs |
      | 2 epochs | 8     | 2      |
      | 10 steps | 10    | 2.5    |

  @BS-101 @FS-17 @FS-67
  Scenario Outline: A layout that cannot be learnt is complained of, before the model is loaded
    Given "other", the tiny model packed with <template>, its "hf/config.json" then given twice its "hidden_size", so that it cannot be loaded
    And "one", one training example of <messages>
    When "train" is called on a server with the model "other", the examples "one", 2 steps and the device "cpu"
    Then the answer is a complaint naming the digest of "<artifact>", its reason holding "<holds>"
    And no status of the run names a step

    Examples:
      | template                                                                                     | messages                                       | artifact | holds            |
      | its own chat template                                                                        | a user message and an answer                   | other    | cannot be loaded |
      | a chat template that begins a conversation otherwise where it is asked for an answer         | a user message and an answer                   | one      | message 1        |
      | a chat template that writes no assistant message, and no heading where it is asked for one   | a user message and an answer                   | one      | message 1        |
      | a chat template that raises on a system message                                              | a system message, a user message and an answer | one      | message 2        |

  @BS-102 @FS-20 @FS-67
  Scenario: An assistant message before the first user message is in the prompt and not learnt
    Given "strict", the tiny model packed with a chat template that raises when a conversation has no user message
    And "greeted", one training example of an assistant message, a user message and an answer
    When "train" is called on a server with the model "strict", the examples "greeted", "trial" 5 and the device "cpu"
    Then the report gives 1 step, its tokens as many as Transformers gives the answer's prompt, the first assistant message in it, and what follows the prompt, each on its own
    And its "learnt" is as many as it gives what follows the prompt
    When "train" is called on that server with the model "strict", the examples "greeted", 2 steps and the device "cpu"
    Then the result names at "weights" a weights artifact

  @BS-103 @FS-17 @FS-37
  Scenario Outline: A sequence over the length limit is named by its answer
    Given "mixed", one artifact of JSON Lines whose line 2 holds two answers, its messages 1 and 3, the sequence of message 3 alone being above 512 tokens
    When "train" is called on a server with the model "tiny", the examples "mixed", a "max_seq_len" of 512, the device "cpu" and <trial>
    Then <outcome>

    Examples:
      | trial       | outcome                                                                                                                                                              |
      | "trial" 5   | the report lists under "overLimit" exactly one sequence, with the digest of "mixed", "line" 2, "message" 3 and its tokens, and a step has the tokens of the sequence of message 1 of line 2 |
      | no "trial"  | the answer is a complaint naming the digest of "mixed", its reason holding "line 2", "message 3", that sequence's tokens and "512"                                     |

  @BS-104 @FS-25
  Scenario: A checkpoint is resumed whatever a step's time limit
    Given the fine-tune with a checkpoint every 5 and "test_exit_after_step" 12 was called on a server, and was answered an error with the class "transient"
    When the fine-tune is called on that server again with a checkpoint every 5 and "step_timeout" 900
    Then the weights' "academia.json" gives 20 steps, "resumedFrom" 10 and "checkpointDiscarded" null

  @BS-105 @FS-25
  Scenario: A discarded checkpoint stays until another is written
    Given the fine-tune with a checkpoint every 5 and "test_exit_after_step" 12 was called on a server, and was answered an error with the class "transient"
    And its checkpoint is noted
    When the fine-tune is called on that server again with a checkpoint every 5, rank 4, "step_timeout" 5 and "test_stall_at_step" 3
    Then the answer is an error with the class "capability"
    And the checkpoint is byte for byte as it was
    When the fine-tune is called on that server again with a checkpoint every 5
    Then the weights' "academia.json" gives 20 steps, "resumedFrom" 10 and "checkpointDiscarded" null

  @BS-106 @FS-25
  Scenario: A checkpoint with no count of sequences is discarded
    Given the fine-tune with a checkpoint every 5 and "test_exit_after_step" 12 was called on a server, and was answered an error with the class "transient"
    And "sequences" is taken out of its checkpoint's "run.json", which gave it as 8
    When the same call is made on that server again
    Then the weights' "academia.json" gives 20 steps, "resumedFrom" null and "checkpointDiscarded" "examples"
```

## Part 3 — Judging

```gherkin
@part-3
Feature: Judging

  @BS-51 @FS-40
  Scenario: answer answers every case, the model loaded once
    Given a server
    And the tiny weights
    And a cases artifact of three lines, numbered 4, 7 and 9, each a different user message
    When the client calls "answer" with the weights and the cases
    Then the call completes with 3 answers, naming the cases 4, 7 and 9 in that order
    And each answer is a text
    And the result's structuredContent holds "answers" and no other key
    And the server's standard error holds "academia answer: model.gguf loaded on cpu" exactly once

  @BS-52 @FS-41
  Scenario: A case is completed greedily, with thinking off
    Given a server
    And the tiny weights
    And a cases artifact whose cases 1 and 2 hold the same messages with the seeds 0 and 5, and whose case 3 holds other messages
    When the client calls "answer" with the weights and the cases, twice
    And the client calls "answer" with case 3 and weights packed from the tiny model with a chat template that raises an error unless enable_thinking is false
    Then the answers to cases 1 and 2 are equal
    And each answer of the second call equals that of the first
    And the last call completes with 1 answer

  @BS-53 @FS-42
  Scenario: answer runs as a task
    Given a server
    And the tiny weights
    When the client calls "answer" with the weights and 3 cases, and asks tasks/get until the task ends
    And the client calls "answer" with the weights and 200 cases, and sends tasks/cancel once a status names a case
    And a client declaring no tasks calls "answer" with the weights and 3 cases, and reads the run with "view" until it ends
    Then the first call is answered with a task within 30 seconds
    And each of its status messages is "starting on cpu", or "case" and a number "of 3"
    And it completes with 3 answers
    And the second task is "cancelled" within 30 seconds
    And no "academia-complete" process is left in the server's container
    And the third call is answered at once with a "run"
    And its "view" ends "completed", with a result holding 3 answers

  @BS-54 @FS-43
  Scenario: answer refuses weights it cannot load
    Given a server
    And a cases artifact of 3 cases
    When the client calls "answer" with the cases artifact itself as the weights
    And the client calls "answer" with the tiny weights with model.gguf taken out of the tar
    And the client calls "answer" with the tiny weights and no cases
    Then the first two calls end with a complaint naming that call's weights artifact
    And the first complaint's reason holds "not a weights artifact"
    And the second complaint's reason holds "holds no model.gguf"
    And the third is a complete result with isError true, of the class "underspecified", naming "cases"
    And the third is no task
    And the server's standard error holds no line "academia answer: model.gguf loaded"

  @BS-55 @FS-44
  Scenario Outline: answer refuses cases it cannot answer, naming the line
    Given a server
    And <weights>
    When the client calls "answer" with the weights and a cases artifact <which>
    Then the call ends with a complaint naming the cases artifact, its reason beginning "<begins>"
    And no case is answered

    Examples:
      | weights | which | begins |
      | the tiny weights | whose line 2 is not JSON | line 2 |
      | the tiny weights | whose case 5, on line 2, has an item with no messages | line 2, case 5 |
      | the tiny weights | whose lines 1 and 3 both name case 3 | line 3, case 3 |
      | the tiny weights | whose case 1 has the seed "x" | line 1, case 1 |
      | the tiny weights | whose case 1 has the seed 1.0 | line 1, case 1 |
      | the tiny weights | whose case 1 has the seed 1e0 | line 1, case 1 |
      | the tiny weights | whose line 1 gives its case as 1.0 | line 1 |
      | the tiny weights | that is empty | the cases hold no case |
      | weights packed from the tiny model with a chat template that raises an error on a system message | whose case 1 holds a system message | line 1, case 1 |

  @BS-56 @FS-45
  Scenario Outline: answer answers on the CPU with the threads it is given
    Given <server>
    And the tiny weights
    When the client calls "answer" with the weights and 2 cases
    Then the call completes with 2 answers
    And the result's "_meta" gives "academia/device" with the device "cpu" and <threads> threads

    Examples:
      | server | threads |
      | a started server with no resources file | 4 |
      | a started server whose resources file is {"cpus": 2} | 2 |
      | a started server whose resources file is {"cpus": 1.5} | 1 |
      | a server started with --device cpu in a container limited to processors 0 to 2 | 3 |

  @BS-57 @FS-45 @gpu
  Scenario: answer answers on the Arc it is given
    Given a started server of the image on homelab, its resources file listing one GPU of the kind "arc"
    And the tiny weights
    When the client calls "answer" with the weights and 2 cases
    Then the call completes with 2 answers
    And the result's "_meta" gives "academia/device" with the device "xpu:0" and the kind "arc"

  @BS-58 @FS-46
  Scenario: A GPU answer cannot use is the call's error
    Given a started server of the image, its resources file listing one GPU of the kind "test", with no device behind it
    And the tiny weights
    When the client calls "answer" with the weights and 2 cases
    Then the call ends with isError true, of the class "capability"
    And its text names "test" and says no SYCL device was found
    And the result holds no "answers"

  @BS-59 @FS-46 @cuda-image
  Scenario: The CUDA image refuses a GPU for answer
    Given a started server of the CUDA image, its resources file listing one GPU of the kind "test"
    And the tiny weights
    When the client calls "answer" with the weights and 2 cases
    Then the call ends with isError true, of the class "capability"
    And its text names "test" and says the image answers on the CPU alone
    And the result holds no "answers"

  @BS-60 @FS-47
  Scenario: validate names every chat example train refuses by its shape
    Given a server
    And a JSON Lines file of 10 lines, whose line 3 ends with a "user" message, line 6 is not JSON and line 9 has the role "tool"
    When the client, declaring tasks, calls "validate" with the file and the kind "chat"
    And the client, declaring tasks, calls "validate" with the same file without lines 3, 6 and 9, and the kind "chat"
    Then the first is a complete result whose structuredContent is "fail" with a "why" of 3 lines
    And the lines name lines 3, 6 and 9, each with the reason train gives for it
    And the second is a complete result whose structuredContent is "pass" with a "why"
    And neither is a task

  @BS-61 @FS-47
  Scenario: validate and train judge a shape by one rule
    Given a server
    When the client calls "validate" with the kind "chat" on each item part 2's scenarios have train refuse for its shape, and on each they have it accept
    Then each item train refuses is "fail", its line holding the reason of train's complaint about it
    And each item train accepts is "pass"

  @BS-62 @FS-48
  Scenario Outline: validate names a corpus file pretrain refuses
    Given a server
    When the client calls "validate" with the kind "corpus" on <file><separator>
    Then the result is "<result>"<line>

    Examples:
      | file | separator | result | line |
      | an empty file |  | fail | , its why holding "not a text item: empty" |
      | a file whose byte 40 does not decode as UTF-8 |  | fail | , its why holding "not a text item" and naming byte 40 |
      | a file of "---" lines alone | , with the separator "---" | fail | , its why holding "no document: every line is white space or the separator" |
      | a file of two documents divided by "---" | , with the separator "---" | pass |  |

  @BS-63 @FS-49
  Scenario Outline: validate refuses arguments it cannot judge by
    Given a server
    And a chat file of 2 valid examples
    When the client calls "validate" <arguments>
    Then the result is complete, with isError true, of the class "underspecified"
    And its text names "<argument>"
    And it holds no "result"

    Examples:
      | arguments | argument |
      | with the file and the kind "images" | kind |
      | with the file and no kind | kind |
      | with the file, the kind "chat" and the separator "---" | separator |
      | with the file, the kind "corpus" and a separator holding a line ending | separator |
      | with the kind "chat" and no file | file |

  @BS-64 @FS-50
  Scenario Outline: academia validate judges a file for a person
    Given a container of the image
    When "academia validate <arguments>" is run in it
    Then it exits <status>
    And <output>

    Examples:
      | arguments | status | output |
      | --kind chat on BS-60's 10-line file | 1 | it prints to standard output the 3 lines "validate" gives as its why for that file |
      | --kind chat on BS-60's file without lines 3, 6 and 9 | 0 | it prints nothing |
      | --kind corpus on an empty file | 1 | it prints a line holding "not a text item" |
      | --kind images on BS-60's file | 3 | it writes one line to standard error naming "--kind" |
      | --kind chat with no FILE, /run/drome/output holding a bad example | 3 | it writes one line to standard error naming FILE |
      | --kind chat on a FILE that does not exist | 3 | it writes one line to standard error naming that file |

  @BS-107 @FS-69
  Scenario Outline: How answer ends when its completer does
    Given <server>
    And the tiny weights
    When the client calls "answer" with the weights, 3 cases and "test_end" "<end>"
    Then the call ends with isError true, of the class "<class>"
    And its text says "<says>"
    And the result holds no "answers"

    Examples:
      | server   | end                      | class      | says                      |
      | a server | completer-loading:error  | capability | could not be loaded       |
      | a server | completer-loading:killed | capability | could not be loaded       |
      | a server | completer-context:error  | capability | no context could be made  |
      | a server | completer-context:killed | transient  | after 0 answers           |
      | a server | completer-answer:error   | transient  | after 1 answers           |
      | a server | completer-answer:killed  | transient  | after 1 answers           |

    @gpu
    Examples:
      | server                                                                                         | end                     | class      | says                                                        |
      | a started server of the image on homelab, its resources file listing one GPU of the kind "arc" | completer-context:error | capability | no context could be made for the model on the GPU given (arc) |
```

## Part 4 — The image

```gherkin
@part-4
Feature: The image

  @BS-65 @FS-51
  Scenario: The image holds academia for Intel's GPUs
    Given the image
    When its files and its package database are listed
    Then it holds "/opt/academia/src", "/opt/academia/venv", "academia" on its PATH, "convert_hf_to_gguf.py", "llama-quantize", "llama-tokenize", "academia-complete" and "academia-complete-sycl"
    And "libze1" and "libze-intel-gpu1" are installed
    And "cmake", "g++" and every "intel-oneapi-*" package are not installed
    And in a container of the image given no GPU, "ldd" finds inside the image every library "academia-complete-sycl" loads
    And "academia-complete-sycl" run on the tiny model's model.gguf exits saying it finds no SYCL device

  @BS-66 @FS-52 @cuda-image
  Scenario: The CUDA image holds academia for NVIDIA's GPUs
    Given the CUDA image
    When its files, its package database and its config are read
    Then it holds "academia", "academia-complete", "convert_hf_to_gguf.py", "llama-quantize" and "llama-tokenize"
    And "nvidia-cuda-runtime" is installed in "/opt/academia/venv"
    And no file is named "academia-complete-sycl" or "libcuda.so*"
    And neither "libze1" nor "libze-intel-gpu1" is installed
    And its config's environment gives "LD_LIBRARY_PATH=/usr/lib/wsl/lib" and "ACADEMIA_BACKEND=cuda"

  @BS-67 @FS-53
  Scenario: The version is pyproject.toml's
    Given the version that pyproject.toml gives at the commit
    When "academia --version" is run in a container of the image
    And the client asks a server "server/discover"
    Then the command prints "academia" and that version, and exits 0
    And the server's version is that version

  @BS-68 @FS-54
  Scenario: build.py builds from this repository's root and names its image
    Given the image, and the record of its build
    When the images of its namespace and of "drome" are listed
    And "build.py" is run from the repository's "src" folder
    Then its namespace lists the image with the digest the build wrote on its last line
    And "drome" lists the same "academia:" images and the same base image, with the same digests, as before the build
    And the run from "src" exits non-zero, naming the folder

  @BS-69 @FS-55
  Scenario: --archive keeps the image, and --no-import imports nothing
    Given the image
    When build.py is run with "--namespace" its namespace, "--tag" its tag with "-a" after it, "--archive" a file and "--no-import"
    And the file is imported into a second namespace, the image's with "-a" after it
    Then the image's namespace holds no image of the new tag
    And the file is an OCI archive whose index names the image of the new tag
    And the image imported into the second namespace has the digest the build wrote

  @BS-70 @FS-56 @FS-57
  Scenario: The image's layers are zstd-compressed, and under 3 GiB
    Given the image
    When its manifest and its config are read
    Then every layer's mediaType is "application/vnd.oci.image.layer.v1.tar+zstd"
    And each "rootfs.diff_ids" entry is the SHA-256 of its layer decompressed
    And the layers' sizes sum to less than 3221225472 bytes

  @BS-71 @FS-56 @FS-57 @cuda-image
  Scenario: The CUDA image's layers are zstd-compressed, and under 3 GiB
    Given the CUDA image
    When its manifest and its config are read
    Then every layer's mediaType is "application/vnd.oci.image.layer.v1.tar+zstd"
    And each "rootfs.diff_ids" entry is the SHA-256 of its layer decompressed
    And the layers' sizes sum to less than 3221225472 bytes

  @BS-72 @FS-58
  Scenario: The image names its GPU backend and its probe
    Given the image
    When its config and its "/var/lib/dpkg/status" are read
    Then its label "org.drome.gpu.backend" is "xpu"
    And its label "org.drome.gpu.userspace" is "level-zero", the version of "libze1" in that file, "; compute-runtime", and the version of "libze-intel-gpu1" there
    And its label "org.drome.gpu.probe" is the JSON array ["academia", "probe"]
    And no other label's name begins "org.drome."

  @BS-73 @FS-58 @cuda-image
  Scenario: The CUDA image names its GPU backend and its probe
    Given the CUDA image
    When its config and the METADATA of "nvidia-cuda-runtime" in "/opt/academia/venv" are read
    Then its label "org.drome.gpu.backend" is "cuda"
    And its label "org.drome.gpu.userspace" is "cuda-runtime" and the version that METADATA gives
    And its label "org.drome.gpu.probe" is the JSON array ["academia", "probe"]
    And no other label's name begins "org.drome."

  @BS-74 @FS-59
  Scenario Outline: Nothing of drome is inside
    Given <image>
    When its files are listed and its config is read
    And the text of every file under "/opt/academia/src" and of "/usr/local/bin/academia" is searched for "/run/drome", "drome-input" and "SCHEMA.yaml"
    And a started server of it, whose container also holds "/run/drome/resources.json" listing a GPU, is called with "answer" on 2 cases of the tiny weights
    Then no file is named "SCHEMA.yaml" or "drome-input"
    And the search finds none of the three
    And the config sets no environment variable whose name begins "DROME_"
    And the call completes with 2 answers, its "academia/device" giving the device "cpu"

    Examples:
      | image |
      | the image |

    @cuda-image
    Examples:
      | image |
      | the CUDA image |

  @BS-75 @FS-60
  Scenario: What left with the move is gone
    Given a container of the image
    And a server
    When "academia check --cases", "academia append" and "academia corpus" are each run in the container
    And "academia --help" is run in the container
    And the client lists the server's tools, and calls "corpus" with {"kind": "text", "seeds": []}
    Then each of the three exits 2, its standard error naming its command as an invalid choice
    And the help names the commands "serve", "pack", "validate" and "probe", and no other
    And the list holds no tool "corpus"
    And the call is answered with the JSON-RPC error -32602, naming "corpus"

  @BS-76 @FS-61
  Scenario: academia probe fails where the image sees no xpu device
    Given a container of the image given no GPU
    When "academia probe" is run in it
    Then it exits 1
    And it prints nothing to standard output
    And it writes to standard error a line beginning "academia probe:" and saying "no xpu device"

  @BS-77 @FS-61 @cuda-image
  Scenario: academia probe fails where the CUDA image sees no cuda device
    Given a container of the CUDA image given no GPU
    When "academia probe" is run in it
    Then it exits 1
    And it prints nothing to standard output
    And it writes to standard error a line beginning "academia probe:" and saying "no cuda device"

  @BS-78 @FS-61 @gpu
  Scenario: academia probe passes on homelab's Arc
    Given a container of the image given homelab's Arc
    When "academia probe" is run in it
    Then it exits 0
    And its last line on standard output is a JSON object whose "device" is "xpu:0"
    And its "maxDifference" is at most 0.001
    And its "facts.driver" is a text

  @BS-79 @FS-62
  Scenario Outline: --device names a device of the image's backend
    Given a container of the image given no GPU
    When "academia serve <arguments>" is started in it
    Then <outcome>

    Examples:
      | arguments | outcome |
      | --http 127.0.0.1:<a free port> --state <a fresh folder> | it serves, its first line on standard error naming the device "cpu", and its "answer" on 2 cases of the tiny weights gives the device "cpu" |
      | --http 127.0.0.1:<a free port> --device cuda:0 | it exits 2, naming "--device", and serves nothing |
      | --http 127.0.0.1:<a free port> --device gpu | it exits 2, naming "--device", and serves nothing |
      | --device cpu | it exits 2, naming "--device", and serves nothing |
```

## Part 5 — The release

Procedures, run by the coordinating session at a release and noted under `test/runs/`. No feature
file is generated from this block.

```gherkin
@part-5
Feature: The release

  @BS-80 @FS-63
  Scenario: A release is a tag on main whose version is the build's
    Given a release's run of the workflow
    And a tag "academia-v0.0.0" pushed on main's head, whose pyproject.toml holds another version
    When both runs are read, and the second tag is deleted
    Then the release's run checked the version against pyproject.toml and the image, and that the commit is on main, before it built
    And the second run failed at the version, building nothing

  @BS-81 @FS-64
  Scenario: A release builds both images, and keeps them with their digests
    Given a release of academia that its run made
    When its files are downloaded, and each archive is imported into a fresh namespace
    Then every sum of "SHA256SUMS" matches its file
    And each image's digest is the one "DIGESTS" and the release's notes give
    And each image read from the registry, with no account, has that digest
    And "academia --version" prints the version in both images

  @BS-82 @FS-65
  Scenario: A release opens the pull request that moves drome's pin
    Given the first release after drome holds "tools/academia.pin"
    When the pull request its run opened in "gitea/drome" is read
    Then it is "drome-coder"'s, from the branch "academia/" and the release's version
    And it changes "tools/academia.pin" alone, to the release's version, image references and registry addresses
```
