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
