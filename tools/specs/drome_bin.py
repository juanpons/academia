"""Prints the path of the pinned drome, after checking that the file there is the one pinned.

    python tools/specs/drome_bin.py

Reads tools/drome.pin. Exits 1, saying why, when the file is missing or its SHA-256 is not the
pinned one, so that CI never judges academia with another drome than the one recorded. Used as
`DROME_BIN=$(python tools/specs/drome_bin.py)`.
"""
import hashlib
import sys
from pathlib import Path

PIN = Path(__file__).resolve().parents[1] / "drome.pin"


def main():
    pin = dict(line.split("=", 1) for line in PIN.read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.startswith("#"))
    path = Path(pin["path"])
    if not path.is_file():
        sys.exit(f"FAIL the pinned drome is not at {path}")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != pin["sha256"]:
        sys.exit(f"FAIL {path} is not the pinned drome: its SHA-256 is {digest.hexdigest()}, the pin says {pin['sha256']}")
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
