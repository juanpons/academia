"""Copies a part's Gherkin from BEHAVIOUR-SPECS.md into test/features/, unchanged.

    python tools/specs/regen_features.py 1 [2 ...] write these parts' feature files
    python tools/specs/regen_features.py           rewrite the feature files that already exist
    python tools/specs/regen_features.py --check   fail if a feature file differs from its block

The Markdown stays the one source; a .feature file is never edited by hand (METHOD.md, "The
sequence for a batch", step 1). A part's feature file is written when its first test session
starts, so which files exist says which parts have started; check_coverage.py reads it that way.
Taken from drome's script of the same name, with parts where drome has areas.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BS = ROOT / "specs" / "BEHAVIOUR-SPECS.md"
FEATURES = ROOT / "test" / "features"


def slug(title):
    t = re.sub(r"['’]", "", title.lower())
    return re.sub(r"[^a-z0-9.]+", "-", t).strip("-")


def parts():
    """Part -> (path of its feature file, its Gherkin block), in the order of the specs."""
    md = BS.read_text(encoding="utf-8")
    out, part, title = {}, None, None
    for m in re.finditer(r"^## Part (\d+) — ([^\n]+)$|^```gherkin\n(.*?)^```", md, re.M | re.S):
        if m.group(1):
            part, title = m.group(1), m.group(2)
            continue
        block = m.group(3)
        if part is None:
            sys.exit("FAIL a Gherkin block comes before any part")
        if f"@part-{part}" not in block.split("\n", 1)[0].split():
            sys.exit(f"FAIL the block under part {part} is not tagged @part-{part}")
        if part in out:
            sys.exit(f"FAIL part {part} has two Gherkin blocks")
        out[part] = (FEATURES / f"part-{part}-{slug(title)}.feature", block)
    return out


def main(args):
    known = parts()
    present = {p.resolve() for p in FEATURES.rglob("*.feature")} if FEATURES.is_dir() else set()
    expected = {path.resolve(): (part, block) for part, (path, block) in known.items()}

    if args == ["--check"]:
        bad = [f"FAIL {p.relative_to(ROOT).as_posix()} is no part's feature file" for p in sorted(present - set(expected))]
        for p in sorted(present & set(expected)):
            part, block = expected[p]
            if p.read_bytes() != block.encode("utf-8"):
                bad.append(f"FAIL {p.relative_to(ROOT).as_posix()} differs from part {part} in BEHAVIOUR-SPECS.md")
        for m in bad:
            print(m)
        print(f"ok   {len(present)} feature files match the specs" if not bad else f"{len(bad)} failures")
        return 1 if bad else 0

    unknown = [a for a in args if a not in known]
    if unknown:
        sys.exit(f"FAIL no such part: {', '.join(unknown)}")
    chosen = args or [part for part, (path, _) in known.items() if path.resolve() in present]
    FEATURES.mkdir(parents=True, exist_ok=True)
    for part in chosen:
        path, block = known[part]
        path.write_bytes(block.encode("utf-8"))
        print(f"wrote {path.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
