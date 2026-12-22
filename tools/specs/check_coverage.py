"""Turns a behave JSON report into a result per requirement, and applies test/GATE.

    python tools/specs/check_coverage.py <behave JSON report>

Reports each FS as passed, failed or not run, for every part whose feature file exists (a part's
file is written when its first test session starts). A scenario is closed when test/GATE names
it. Fails if:

- a closed scenario did not pass ("The gate");
- a scenario of a started part produced no result, or fewer results than its Examples have rows: a step
  file that crashed on import would otherwise pass unseen;
- test/GATE names a scenario that does not exist.

Scenarios that are not closed may fail; that is a batch being built. A scenario tagged @gpu or
@cuda-image is not read here: CI has no GPU and builds the CUDA image only at a release; such a
scenario is run by procedure. test/GATE holds, on each
line that is not a comment, one scenario (`BS-7`) or a range (`BS-1..BS-18`). Taken from drome's
check of the same name.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from gherkin.parser import Parser

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regen_features import ROOT, parts  # noqa: E402

GATE = ROOT / "test" / "GATE"
# What CI does not run: a scenario, or a table of Examples, with one of these tags.
BY_PROCEDURE = {"gpu", "cuda-image"}


def scenarios(block):
    """A block's scenarios as (BS id, FS ids, results expected): one per Examples row. A
    scenario or an Examples table tagged @gpu or @cuda-image is left out: it is run by
    procedure."""
    out = []
    for c in Parser().parse(block)["feature"]["children"]:
        s = c.get("scenario")
        if not s:
            continue
        tags = [t["name"].lstrip("@") for t in s["tags"]]
        if BY_PROCEDURE & set(tags):
            continue
        bs = next(t for t in tags if re.fullmatch(r"BS-\d+", t))
        fs = [t for t in tags if re.fullmatch(r"FS-\d+", t)]
        tables = s.get("examples") or []
        run = [e for e in tables if not BY_PROCEDURE & {t["name"].lstrip("@") for t in e.get("tags") or []}]
        if tables and not run:
            continue
        rows = sum(len(e.get("tableBody") or []) for e in run)
        out.append((bs, fs, rows or 1))
    return out


def gate():
    closed, bad = set(), []
    if not GATE.exists():
        return closed, bad
    for line in GATE.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"BS-(\d+)(?:\.\.BS-(\d+))?", line)
        if not m:
            bad.append(f"FAIL test/GATE: '{line}' is neither a scenario nor a range")
            continue
        closed |= {f"BS-{n}" for n in range(int(m.group(1)), int(m.group(2) or m.group(1)) + 1)}
    return closed, bad


def main(report_path):
    known = parts()
    closed, bad = gate()
    every = {bs for _, block in known.values() for bs, _, _ in scenarios(block)}
    every |= {t.lstrip("@") for _, block in known.values() for t in re.findall(r"@BS-\d+", block)}
    bad += [f"FAIL test/GATE names {b}, which is no scenario" for b in sorted(closed - every, key=lambda s: int(s[3:]))]

    results = defaultdict(list)
    for feature in json.loads(Path(report_path).read_text(encoding="utf-8")):
        for el in feature.get("elements") or []:
            if el.get("type") != "scenario":
                continue
            for t in el.get("tags") or []:
                if re.fullmatch(r"BS-\d+", t.lstrip("@")):
                    results[t.lstrip("@")].append(el.get("status"))

    counts, by_fs = defaultdict(int), defaultdict(list)
    started = [(part, block) for part, (path, block) in known.items() if path.exists()]
    if not started:
        print("no part has a feature file: nothing is under test")
    for part, block in started:
        for bs, fs, rows in scenarios(block):
            ran = [s for s in results.get(bs, []) if s not in ("skipped", "untested")]
            if len(ran) < rows:
                verdict = "no result"
                bad.append(f"FAIL {bs}: {len(ran)} of {rows} results")
            elif all(s == "passed" for s in ran):
                verdict = "passed"
            else:
                verdict = "failed"
                if bs in closed:
                    bad.append(f"FAIL {bs} failed, and it is closed")
            counts[verdict] += 1
            if verdict != "passed":
                print(f"   {bs}: {verdict}" + (" (closed)" if bs in closed else " (being built)"))
            for f in fs:
                by_fs[f].append(verdict)
    for f in sorted(by_fs, key=lambda f: int(f[3:])):
        v = by_fs[f]
        print(f"   {f}: " + ("passed" if all(x == "passed" for x in v) else "failed" if "failed" in v else "not run"))
    if started:
        print("scenarios: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))

    for m in bad:
        print(m)
    print("ok   the gate holds" if not bad else f"{len(bad)} failures")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
