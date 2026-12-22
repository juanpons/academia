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
