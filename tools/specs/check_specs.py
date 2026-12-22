"""Consistency checks over specs/: numbering, cross-references and traceability.

    python tools/specs/check_specs.py

Exits 1 if any check fails, so it can gate a push. Taken from drome's check of the same name,
without the schema and the architecture file, which academia has not.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
fs = (ROOT / "specs" / "FUNCTIONAL-SPECS.md").read_text(encoding="utf-8")
bs = (ROOT / "specs" / "BEHAVIOUR-SPECS.md").read_text(encoding="utf-8")
failures = []


def check(name, ok, detail=""):
    print(("ok  " if ok else "FAIL"), name, detail)
    if not ok:
        failures.append(name)


def numbering(ids):
    """IDs are identifiers, not positions: the set must be 1..n without gaps or repeats, in
    any file order."""
    nums = [int(i.split("-")[1]) for i in ids]
    dupes = sorted({n for n in nums if nums.count(n) > 1})
    gaps = [n for n in range(1, (max(nums) if nums else 0) + 1) if n not in set(nums)]
    return not dupes and not gaps, f"({len(ids)})" + (f" duplicates {dupes}" if dupes else "") + (f" gaps {gaps}" if gaps else "")


ids = re.findall(r"^#### (FS-\d+) ", fs, re.M)
check("FS numbered 1..n, no gaps or repeats", *numbering(ids))
known = set(ids)
# A requirement carried over from drome cites drome's own numbers, "(drome's FS-n, ...)": those
# are not this repository's, and are not checked.
def own(text):
    text = re.sub(r"\(drome's [^()]*\)", "", text)
    return re.sub(r"drome's\s+(?:change to\s+)?(FS|BS)-\d+(?:\s+and\s+(FS|BS)-\d+)?", "", text)
bad = sorted({r for r in re.findall(r"FS-\d+", own(fs) + own(bs)) if r not in known})
check("the specs cite only existing FS", not bad, str(bad) if bad else "")

fenced = "".join(re.findall(r"```gherkin\n(.*?)```", bs, re.S))
bsids = re.findall(r"^\s*@(BS-\d+)", fenced, re.M)
check("BS numbered 1..n, no gaps or repeats", *numbering(bsids))
bad = sorted({r for r in re.findall(r"BS-\d+", own(fs) + own(bs)) if r not in set(bsids)})
check("the specs cite only existing BS", not bad, str(bad) if bad else "")

# DESIGN.md and METHOD.md are not read: the FS numbers they cite are drome's.
blocks = re.split(r"(?=^#### FS-\d+ )", fs, flags=re.M)[1:]
no_verify = [b.split()[1] for b in blocks if "- **Verify:**" not in b]
check("every FS has a Verify line", not no_verify, str(no_verify) if no_verify else "")
early = [b.split()[1] for b in blocks
         if "- **Scenarios:**" in b and "- **Verify:**" in b and b.index("- **Scenarios:**") < b.index("- **Verify:**")]
check("every trace line follows its Verify", not early, str(early) if early else "")

# A requirement's Scenarios line is exactly the scenarios tagged with it, in number order.
tagged = {}
for m in re.finditer(r"^\s*((?:@\S+\s*)+)$", fenced, re.M):
    tags = m.group(1).split()
    for b in [t[1:] for t in tags if re.fullmatch(r"@BS-\d+", t)]:
        for f in [t[1:] for t in tags if re.fullmatch(r"@FS-\d+", t)]:
            tagged.setdefault(f, []).append(b)
wrong = []
for b in blocks:
    fid = b.split()[1]
    line = re.search(r"^- \*\*Scenarios:\*\* (.*)$", b, re.M)
    said = re.findall(r"BS-\d+", line.group(1)) if line else []
    want = sorted(tagged.get(fid, []), key=lambda s: int(s[3:]))
    if said != want or not want:
        wrong.append(f"{fid}: says {said}, tagged {want}")
check("every FS names the scenarios tagged with it, at least one", not wrong, "; ".join(wrong))

untagged = [b for b in bsids if not any(b in v for v in tagged.values())]
check("every scenario tests a requirement", not untagged, str(untagged) if untagged else "")

sys.exit(1 if failures else 0)
