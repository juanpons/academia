# SPDX-License-Identifier: Apache-2.0
"""Checks that anyone can pull an image, and that it is the one built (FUNCTIONAL-SPECS.md, FS-64):
reads the manifest of `<host>/<path>:<tag>` from its registry with no account, and compares its digest
with the one given. Standard library only. Exits 0 when they are the same, 1 otherwise.

    python3 tools/registry_digest.py ghcr.io/juanpons/academia:0.10.1 sha256:<digest>
"""
import hashlib
import json
import sys
import urllib.error
import urllib.request

MANIFEST = "application/vnd.oci.image.manifest.v1+json"


def digest_of(address):
    """The digest of the manifest at `address`, read with the token the registry gives anyone."""
    host, _, rest = address.partition("/")
    path, _, tag = rest.rpartition(":")
    with urllib.request.urlopen(f"https://{host}/token?service={host}&scope=repository:{path}:pull", timeout=60) as r:
        token = json.load(r)["token"]
    ask = urllib.request.Request(f"https://{host}/v2/{path}/manifests/{tag}",
                                 headers={"Authorization": f"Bearer {token}", "Accept": MANIFEST})
    with urllib.request.urlopen(ask, timeout=60) as r:
        return "sha256:" + hashlib.sha256(r.read()).hexdigest()


def main():
    address, want = sys.argv[1:]
    try:
        got = digest_of(address)
    except urllib.error.URLError as e:
        print(f"{address} cannot be read with no account: {e}")
        return 1
    print(f"{address} {got}" + ("" if got == want else f", not the image built, {want}"))
    return 0 if got == want else 1


if __name__ == "__main__":
    sys.exit(main())
