"""Fails a pull request from the implementing session that changes what judges its code.

    python tools/specs/check_lock.py <base sha> <head sha>

Reads the pull request's author and head branch from PR_AUTHOR and PR_HEAD_REF, never from the
command line: a branch name is chosen by whoever pushed it, and a shell would expand it.

The implementing session is drome-coder, pushing to build/<batch> (METHOD.md, "The sequence for
a batch"). Its pull requests may not change test/, specs/, tools/, .gitea/, nor the documents
that say what is built and how it is judged. Every other pull request passes, so the check can
be required on main. Taken from drome's check of the same name.
"""
import os
import subprocess
import sys

CODER = "drome-coder"
LOCKED = ("test/", "specs/", "tools/", ".gitea/", "METHOD.md", "DESIGN.md", "OPEN.md")


def main(base, head):
    author = os.environ.get("PR_AUTHOR", "")
    ref = os.environ.get("PR_HEAD_REF", "")
    if not author or not ref:
        sys.exit("FAIL PR_AUTHOR and PR_HEAD_REF must be set")
    if author != CODER and not ref.startswith("build/"):
        print(f"ok   {author} from {ref} is not the implementing session")
        return 0
    # --no-renames: a file moved out of a locked folder counts as a change to that folder.
    changed = subprocess.run(["git", "diff", "--no-renames", "--name-only", f"{base}...{head}"],
                             capture_output=True, text=True, check=True).stdout.split()
    touched = [p for p in changed if p.startswith(LOCKED)]
    for p in touched:
        print(f"FAIL {p} is locked against the implementing session")
    if touched:
        print(f"{len(touched)} failures: {author} from {ref} may not change {', '.join(LOCKED)}")
        return 1
    print(f"ok   {len(changed)} files changed, none that judges the code")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
