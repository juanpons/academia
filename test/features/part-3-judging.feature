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
