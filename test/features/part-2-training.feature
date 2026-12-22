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
