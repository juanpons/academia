# academia — method

**Status: chosen by the owner, 2026-11-29, as drome's OQ-79 choices F to K ("Take all F–K").**
How academia is specified, tested, built and released. It is panorama's method, which is
drome's (drome's `code/PLAN.md`) made lighter: academia's own specs, numbered here, its own
tester and coder, and drome's tool specification with `drome tool check` as its gate.

## What is kept from drome, and what is dropped

Kept, because they are what makes the result trustworthy:

- **Specs before code.** Every requirement (FS) says what passes it; every scenario (BS) is
  Gherkin and tests at least one requirement.
- **Tests before code, by another session.** The tester writes the steps from the specs; the
  coder makes them pass and cannot change them.
- **The owner approves** the specs, the tests and each close. An approval is a tag that never
  moves.
- **Open questions in one file**, `OPEN.md`, decided by the owner before they are specified.

Dropped, because academia is one program:

- **No sections and areas.** The specs have parts (below), and a batch of work is named by its
  tag.
- **No ARCHITECTURE.md.** [DESIGN.md](DESIGN.md) says how it is made, and gains an "As built"
  paragraph at each close.
- **No use-case layer, no wiki of its own.** A close updates `README.md`; drome's wiki page
  "Agora and Academia" is drome's, updated at drome's closes.

## The parts

| Part | What it specifies |
|---|---|
| **1. The server** | `academia serve` as a tool server: TOOLS.md's rules, tasks, `view` and `cancel`, artifacts, refusals, the template and the skill it serves |
| **2. Training** | `train`, `pretrain`, the weights artifact, checkpoints, limits and their reasons, `pack` |
| **3. Judging** | `answer` and `validate`, the two calls a drome Check may make (TOOLS.md, T-17) |
| **4. The image** | its two variants, the device a call is given, `probe` and the labels, nothing of drome inside |
| **5. The release** | the tag, the two images and their digests, the release's files, the PR opened in drome |

Parts 1 to 4 are tested the same way: scenarios against `academia serve` started from the image
built at the commit, with no drome, over MCP, or against a command run in the image. Part 5's
scenarios are procedures the coordinating session runs at a release, noted under `test/runs/`,
as panorama's runs on the phone are; no feature file is generated for it.

## Layout

```
DESIGN.md  METHOD.md  OPEN.md  README.md
specs/FUNCTIONAL-SPECS.md      FS-1 onwards, each with Verify and its scenarios
specs/BEHAVIOUR-SPECS.md       BS-1 onwards, Gherkin, tagged @FS-n and @part-n
specs/drome/                   what academia serves for drome: tool.yaml and skills/
src/academia/  bin/  build.py  Containerfile  cuda/  complete.cpp   the coder's
tests/                         the coder's own tests (unittest)
test/features/                 generated from BEHAVIOUR-SPECS.md, never edited by hand
test/steps/  test/doubles/  test/fixtures/   the tester's
test/runs/                     notes of the release procedures
test/GATE                      the scenarios that are closed
tools/                         the checks, the pins, the briefs of the two roles
.gitea/workflows/              CI
```

## The gate

A push to `main`, and a pull request before it merges, must show all of:

1. **The spec checks pass**: numbering, every FS with a scenario, the Gherkin, the features equal
   to the specs.
2. **Every scenario of a closed batch passes** against `academia serve` from the Arc image built
   at that commit.
3. **`drome tool check` writes no `fail`** against it, for the rules academia keeps. The check is
   one drome's, pinned in this repository by `tools/drome.pin`, as panorama's is: a build of
   drome's main by its commit and the binary's digest, until drome has a release with the check.
   CI refuses a binary whose digest is not the pinned one (`tools/specs/drome_bin.py`);
   `DROME_BIN` names another build for a branch or a run by hand.
4. **The coder's own tests pass** (`python3 -m unittest discover tests`).

Scenarios of the batch being built may fail until it closes. A batch closes when its scenarios
pass and the owner says so; its scenarios are then added to `test/GATE`, by their numbers.

## Where it runs

On drome's Linux runner, the label `linux`: `drome-ci-2` on Pc while Pc is up, else `drome-ci`.
academia's jobs and drome's take turns on it. The role sessions use drome's aliases
`drome-ci-tester` and `drome-ci-coder`, which follow drome's CI from one machine to the other,
and keep academia's copies under `~/academia/`.

Images CI builds go into containerd's namespace `academia-ci`, never `drome`, so they never
replace the academia that drome's own suite runs on that machine. CI removes the image it built
when its run ends.

## The sequence for a batch

0. The coordinating session writes the specs; the owner approves; they are tagged `specs-v<n>`.
1. The tester generates the features, writes steps and doubles, and opens a pull request from
   `tests/<batch>`. Every scenario fails, and for the right reason. A step that cannot be
   written as the specs say makes the tester stop and ask.
2. The coder builds on `build/<batch>` until the scenarios and the tool check pass, and opens
   one pull request. It changes nothing under `test/`, `specs/`, `tools/`, `.gitea/`, nor this
   file; a check on the pull request refuses one that does.
3. The close: the scenarios tagged `@gpu` and `@cuda-image` run by the coordinating session and
   noted under `test/runs/`, "As built" in DESIGN.md, `test/GATE`, `README.md`, and a release
   where one is due.

**The tester and the coder are nested sessions** (the owner, 2026-12-01: "i like nested
sessions, from now on we will work in this way"), as in drome's `code/PLAN.md`, "Role sessions
are nested sessions". The coordinating session starts each one at its step, in that role's clone
and under that role's settings, once it has checked that the clone is clean and that no other
session works there. It gives the session an opening line that quotes the owner, and it gives the
owner the line to paste in that session's chat for the brief's "Authorisations". Those, and
approvals of specs, merges, closes and releases, are still the owner's alone. The app starts a
session only in a turn that the owner's own message began.

## Releases

A release is the tag `academia-v<version>` on `main`, the version that `pyproject.toml` holds.
CI builds from it both images, the Arc image `academia:<version>` and `academia:<version>-cuda`,
each as a `ctr` archive, and makes the Gitea release of the tag with them, `SHA256SUMS` and each
image's digest as its files and in its notes. It pushes both images to
`ghcr.io/juanpons/academia`, from which anyone can pull them, with a GitHub token of the owner's
kept as the secret `GHCR_TOKEN` of this repository. CI then opens a pull request in drome's
repository that changes drome's pin of academia (`tools/academia.pin` there) to the new release,
with a token of `drome-coder` kept as a secret too. It merges as any pull request of drome's: on
green, and the owner's word.

What a drome keeps by digest when it installs academia (drome's TOOLS.md, after T-16) changes
only with a new version: each tool's description and parameters, the template
(`specs/drome/tool.yaml`) and the skill (`specs/drome/skills/`). A batch that changes any of
them says so, and its release notes say to install academia again.

## Bugs and questions

A defect is an issue of this repository on Gitea. A question about what academia should do is
written in `OPEN.md` first. What academia needs of drome is asked of drome's coordinating
session, and written in drome's OPEN.md by it.

## Chosen

The owner took the first choice, (a), in each, 2026-11-29: "Take all F–K" (drome's OPEN.md,
OQ-79). The others are kept as what was weighed.

- **F. What the specs cover.** (a) All of academia's own behaviour, restated from drome's areas
  7.4 to 7.8, 7.12, 7.14 and 7.15 in part, and 10.8, and then retired from drome's specs, which
  keep drome's use of academia; (b) only what the move changes, the rest left to drome's suite.
- **G. The history.** (a) A `git subtree split` of drome's `code/academia`, with its history;
  (b) a fresh first commit.
- **H. The role accounts.** (a) drome's two, `drome-tester` and `drome-coder`, given access to
  this repository, with clones at `C:\Projects\academia-tester` and `C:\Projects\academia-coder`;
  (b) two new accounts.
- **I. What CI builds.** (a) The Arc image on every push, the scenarios run against it, and the
  CUDA image only at a release, since no runner has an NVIDIA GPU; (b) the unit tests alone.
- **J. Where a release is published.** (a) As files of the Gitea release: each image a `ctr`
  archive, with `SHA256SUMS` and the image digests; (b) Gitea's container registry, which every
  machine's containerd would have to trust.
- **K. Who coordinates.** (a) drome's coordinating session, "Coding readiness check", for both,
  working here in `C:\Projects\academia`; (b) a session of academia's own.
