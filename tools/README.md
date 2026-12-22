# tools — what judges academia, and the briefs of those who build it

Everything here is covered by the lock ([METHOD.md](/METHOD.md)): the implementing session
cannot change it.

## tools/specs — the checks

Taken from panorama's, which are drome's `tools/python/specs/` cut to what a tool has. They need
the packages of `tools/specs/requirements.txt`.

| Script | Does | Run |
|---|---|---|
| `check_specs.py` | numbering without gaps, citations that exist, a Verify and a scenario for every FS, each Scenarios line equal to the tags | every push |
| `check_gherkin.py` | the Gherkin parses; placeholders and Examples columns match | every push |
| `regen_features.py` | copies a part's Gherkin into `test/features/`; `--check` fails if a file differs | by the tester; `--check` on every push |
| `check_coverage.py` | a behave report as a result per FS, for every started part, with `test/GATE` applied | every push |
| `drome_bin.py` | prints the pinned drome's path, after checking its digest against `tools/drome.pin` | before the tool check, in CI and by a session |
| `check_lock.py` | fails a pull request of `drome-coder` that changes what judges it | every pull request |

## tools/build_image.sh

Builds the image under test into a namespace of academia's, never `drome`, and keeps the build's
record, which BS-68 reads (FUNCTIONAL-SPECS.md, "Starting academia, with no drome"). CI and both
role sessions build with it.

## tools/drome.pin

The drome whose `drome tool check` judges academia (METHOD.md, "The gate", point 3): the commit
it was built from, the binary's SHA-256, and where it is kept on each test machine.

## tools/claude — the role sessions

- **`test-session.md`** and **`implement-session.md`** are the briefs. The owner starts a
  session with the line each brief quotes, naming the batch, the approved tag, the scenarios and
  the coordinating session.
- **`tester.json`** and **`implementer.json`** are each session's early stop, copied to its
  clone's `.claude/settings.local.json` before it starts. They are not what holds: the lock is
  on the account, checked on every pull request.
