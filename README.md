# <img src="academia-title.png" alt="academia" width="569">

> from *Akademeia* = the grove where Plato taught

**academia** is the tool [drome](https://github.com/juanpons/drome) installs to train models. A
drome job calls it to fine-tune a small model on your examples, or to pretrain a tiny one from
text, and drome's checks call it to judge the result.

It is a tool server of the Model Context Protocol (MCP), shipped as a container image:
`academia serve` fine-tunes a base model on chat examples, pretrains a tiny model on text, answers
cases with trained weights, and checks a training file before a run spends a GPU on it. It knows
nothing of drome, so Claude Code or any other MCP client can call it too.

<p><br><img src="academia-a.png" alt="" width="16"><br><br></p>

## Status

**Alpha.** The current release is `academia-v0.10.1`. It comes as
two images: `academia:0.10.1` for Intel Arc GPUs and `academia:0.10.1-cuda` for NVIDIA GPUs. The
six tools and the four commands work and are covered by the behaviour tests, on an Intel Arc GPU
and on the CPU. The NVIDIA image is built and starts, but it has not yet trained on an NVIDIA GPU.

## Install

academia runs on a Linux machine (x86_64) with containerd. Its images are
in GitHub's container registry, and each is a download of about 2.6 GB (2.9 GB for NVIDIA). Pull the
one for an Intel Arc GPU, or for the CPU, and give it the short name this page uses:

```bash
sudo ctr -n drome images pull ghcr.io/juanpons/academia:0.10.1
sudo ctr -n drome images tag ghcr.io/juanpons/academia:0.10.1 academia:0.10.1
```

For an NVIDIA GPU, write `0.10.1-cuda` in place of `0.10.1`, here and below.

`-n drome` is the containerd namespace drome reads its images from. Any other name works if you
use academia without drome.

To build the image from source instead, run `python3 build.py` from this repository's root, as a
user in the group `containerd`, with `zstd` installed. It needs no root and no GPU, and imports
`academia:0.10.1` into the namespace `drome`. Add `--variant cuda` for the NVIDIA image.
[Installation](https://github.com/juanpons/academia/wiki/Installation) has every step.

## Quick start

### With drome

Install academia as a drome tool, once, on drome's machine. The file says what each call may use:

```yaml
# academia-spec.yaml
resources: { gpus: 1, gpuKind: arc, cpus: 4, memoryMiB: 8192, diskMiB: 8000, maxWaitSeconds: 600 }
maxRunSeconds: 3600
```

```bash
drome install --image academia:0.10.1 --name academia --state-mib 4096 --spec academia-spec.yaml -- academia serve
```

drome reads the tool's calls and its skill, `drome-train-model`, from academia itself. Start a
session with your assistant, say *"Install drome's skills"*, and then ask in plain words:

- *Fine-tune a small local model on these examples.*
- *Check this training file before we train on it.*

The skill writes the held-out cases first, sizes the run for your machine, and asks for your yes
before anything trains. Underneath, a job's node calls `academia.train`, and a check calls
`academia.answer` or `academia.validate`.

### Without drome

**The commands** run in a container of the image. This one checks a training file, and needs no
GPU:

```bash
sudo ctr -n drome run --rm --mount type=bind,src=$PWD,dst=/data,options=rbind:ro \
  academia:0.10.1 academia-validate academia validate --kind chat /data/examples.jsonl
```

It exits 0 when `train` would take every example, and otherwise prints one line for each example
it would refuse. The others are `academia pack HF_DIR OUT`, which makes the weights artifact
`train` takes as its base from a Hugging Face model's folder, `academia probe`, which exits 0 when
the GPU computes what the CPU does, and `academia serve`.

**The server**, for any MCP client. Start it at an address, with a folder for its state and a
folder of your files:

<!-- unverified: this ctr line was put together from the options academia's tests and drome's example 21 use; it was not run in this form -->
```bash
mkdir -p ~/academia/state ~/academia/files
sudo ctr -n drome run --rm --net-host \
  --mount type=bind,src=$HOME/academia/state,dst=/state,options=rbind:rw \
  --mount type=bind,src=$HOME/academia/files,dst=/files,options=rbind:rw \
  academia:0.10.1 academia-serve \
  academia serve --http 127.0.0.1:8771 --state /state --files /files --device cpu
```

Once it answers, it writes `academia serve: MCP at http://127.0.0.1:8771/mcp`. Connect your
client to that address. For Claude Code:

<!-- unverified: Claude Code's own command, not part of this repository -->
```bash
claude mcp add --transport http academia http://127.0.0.1:8771/mcp
```

Put a file in `~/academia/files` and ask, for example, *"Validate examples.jsonl as chat examples
with academia"*. A tool takes a file of that folder as `{"path": "examples.jsonl"}`, and writes
the weights it makes under `out/` there.

| Tool | What it does |
|---|---|
| `train` | Fine-tunes a base model's weights on chat examples with LoRA, and answers the merged model. |
| `pretrain` | Learns a tokenizer and a small model from text alone. |
| `answer` | Answers cases with a model's weights, for the caller to judge. |
| `validate` | Names what `train` or `pretrain` would refuse in a training file. |
| `view`, `cancel` | Follow and stop a long run, for a client that keeps no tasks. |

`--device cpu` trains on the CPU, which is slow but needs nothing else. To train on a GPU, the
container must be given the GPU's devices:
[Without drome](https://github.com/juanpons/academia/wiki/Without-drome) says how.

## Documentation

The [user guide](https://github.com/juanpons/academia/wiki/Home) is this repository's wiki:

| Page | Content |
|---|---|
| [Installation](https://github.com/juanpons/academia/wiki/Installation) | Get or build the image for your GPU, check it, import it, upgrade, remove. |
| [Tools](https://github.com/juanpons/academia/wiki/Tools) | Each tool and command: its arguments, its result, and how a run fails. |
| [Without drome](https://github.com/juanpons/academia/wiki/Without-drome) | Run the server alone, on a GPU or the CPU, and connect an MCP client. |
| [Troubleshooting](https://github.com/juanpons/academia/wiki/Troubleshooting) | Reading refusals and failures, and fixes for common problems. |

Using academia from drome is in drome's wiki:
[Tools: Agora, Academia and Panorama](https://github.com/juanpons/drome/wiki/Tools).

## Project structure

| Path | What it is |
|---|---|
| [`DESIGN.md`](DESIGN.md) | What academia is, what was decided, and what is built. |
| [`METHOD.md`](METHOD.md) | How it is specified, tested, built and released. |
| [`OPEN.md`](OPEN.md) | Questions about what academia should do, before they are specified. |
| [`specs/`](specs/) | The [functional](specs/FUNCTIONAL-SPECS.md) and [behaviour](specs/BEHAVIOUR-SPECS.md) specs (Gherkin). [`specs/drome/`](specs/drome/) is what academia serves for drome: its tool template and the skill `drome-train-model`. |
| [`src/academia/`](src/academia/), [`bin/`](bin/) | The implementation, in Python. |
| [`complete.cpp`](complete.cpp) | The program `answer` completes its cases with, built on llama.cpp. |
| [`build.py`](build.py), [`Containerfile`](Containerfile), [`cuda/`](cuda/) | The build of both images, with no image builder. |
| [`tests/`](tests/) | The unit tests. |
| [`test/`](test/) | The behaviour tests, run with `behave`: `features/` generated from the Gherkin, `steps/`, `doubles/` and `fixtures/`; [`GATE`](test/GATE) lists the scenarios that are closed; `runs/` holds the notes of each release. |
| [`tools/`](tools/README.md) | The spec checks CI runs, and the pin of the drome that checks academia as a tool. |

## The drome family

| Project | What it is |
|---|---|
| [drome](https://github.com/juanpons/drome) | Runs agentic work as a graph of models and programs, under budgets, checks and policies. |
| [agora](https://github.com/juanpons/drome/tree/main/code/crates/agora) | Holds the conversations between agents, and with you. It ships with drome. |
| **academia** (this repository) | A tool that fine-tunes and pretrains small models. drome installs it to train models. |
| [cronica](https://github.com/juanpons/cronica) | A tool that captures a Windows computer's screen, camera and microphone. drome installs it to let a job or an assistant take photos and recordings, and talk with the person there. |
| [panorama](https://github.com/juanpons/panorama) | An Android app that lets a person holding a phone exchange photos, speech and texts with a job or an assistant. |
| [piloto](https://github.com/juanpons/piloto) | A tool that pilots a Parrot Jumping Sumo mini-drone. drome installs it to let a job or an assistant drive the drone and see through its camera. |
| [dromos](https://github.com/juanpons/dromos) | A research operating system for agents, on which drome's parts will run as separate services. |

**agora**, **academia**, **cronica**, **panorama** and **piloto** are MCP servers. Each can also run on
its own, outside **drome**, connected directly to your harness (Claude Code, Codex or any other MCP
client).

## Community

Issues and pull requests are welcome.

- **Ask** a question or share an idea in [Discussions](https://github.com/juanpons/academia/discussions).
- **Report** with an issue. Say whether it is a bug, a defect in the specs or an enhancement, what
  you did, what academia did, and what the specs say.
- **Report a security problem** [privately](https://github.com/juanpons/academia/security/advisories/new), not
  in an issue.
- **Change** the specs before the code. This project is spec-driven: an enhancement starts as a
  question in [OPEN.md](OPEN.md), then becomes functional and behaviour specs in [`specs/`](specs/),
  then tests, then code. [METHOD.md](METHOD.md) describes the flow.
- **Check** before a pull request: the spec checks in [`tools/`](tools/README.md), the unit tests
  in `tests/` and the behaviour tests in `test/` must pass.

Contributions are accepted under the project's license.

## License

[Apache License 2.0](LICENSE). Third-party code this repository carries is listed in [NOTICE](NOTICE).
