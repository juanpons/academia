"""What academia serves for drome, as MCP resources: its template `drome://tool.yaml` (FS-11) and the
files of its skill under `skill://` (FS-12). They are the files of this repository's `specs/drome`,
byte for byte, which the image holds in a folder of their own, apart from academia's code (FS-59)."""
import os
from pathlib import Path

FOLDER = Path(os.environ.get("ACADEMIA_SERVED") or "/opt/academia/served")
TEMPLATE = "drome://tool.yaml"
TYPES = {".md": "text/markdown", ".yaml": "application/yaml", ".yml": "application/yaml",
         ".json": "application/json"}


def resources(folder=None):
    """{uri: {"name", "mimeType", "text"}} of every resource, the template first."""
    folder = Path(folder or FOLDER)
    files = {TEMPLATE: folder / "tool.yaml"}
    skills = folder / "skills"
    for path in sorted(skills.rglob("*")):
        if path.is_file():
            files["skill://" + path.relative_to(skills).as_posix()] = path
    # Read as bytes: a text read would change its line endings.
    return {uri: {"name": uri.split("://", 1)[1], "mimeType": TYPES.get(path.suffix, "text/plain"),
                  "text": path.read_bytes().decode("utf-8")}
            for uri, path in files.items()}
