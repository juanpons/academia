"""The Gherkin of BEHAVIOUR-SPECS.md parses, and every placeholder has its Examples column.

    python tools/specs/check_gherkin.py

Taken from drome's check of the same name.
"""
import re
import sys
from pathlib import Path

from gherkin.parser import Parser

ROOT = Path(__file__).resolve().parents[2]
md = (ROOT / "specs" / "BEHAVIOUR-SPECS.md").read_text(encoding="utf-8")
bad = []
for b in re.findall(r"```gherkin\n(.*?)```", md, re.S):
    feat = Parser().parse(b)["feature"]
    scen = [c["scenario"] for c in feat["children"] if "scenario" in c]
    print(feat["name"], "-", len(scen), "scenarios")
    for s in scen:
        ex = sum(len(e["tableBody"]) for e in s.get("examples", []))
        tags = " ".join(t["name"] for t in s["tags"])
        print(" ", tags, "|", s["name"], f"({ex} examples)" if ex else "")
        used = {p for st in s["steps"] for p in re.findall(r"<([^<>]+)>", st["text"])}
        for e in s.get("examples", []):
            cols = {c["value"] for c in e["tableHeader"]["cells"]} if e.get("tableHeader") else set()
            for c in sorted(cols - used):
                bad.append(f"{tags}: Examples column <{c}> is used by no step")
            for p in sorted(used - cols):
                bad.append(f"{tags}: placeholder <{p}> has no Examples column")
        if used and not s.get("examples"):
            bad.append(f"{tags}: placeholders {sorted(used)} with no Examples")

for m in bad:
    print("FAIL", m)
print("ok   every Examples column and placeholder match" if not bad else f"{len(bad)} failures")
sys.exit(1 if bad else 0)
