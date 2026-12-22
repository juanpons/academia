"""The image under test, read from containerd (FUNCTIONAL-SPECS.md, "Starting academia, with no
drome").

- **Which image.** `ACADEMIA_IMAGE` names it in the namespace `ACADEMIA_NAMESPACE`, `academia-ci`
  when not set; `ACADEMIA_CUDA_IMAGE` names the CUDA image there. With neither set, or the image
  not there, what needs it fails saying so (Missing, an AssertionError).
- **What is read of it** comes through containerd's API: `ctr images ls`, and `ctr content get`
  for its manifest, its config and its layers. None of it needs root.
- **Its root.** `ctr run <image>` mounts the image on the client's side, which only root may, so
  its layers are unpacked into a folder of the test's own, whiteouts applied, and containers run
  from that folder, mounted read-only (support/containers.py). The folder is made once for each
  run of behave, beside no other run's, and removed when the run ends; one whose run was killed
  is removed by the next. It is 14 GiB or so: with `ACADEMIA_TEST_ROOTS` naming a folder, the roots are
  kept there under the image's digest, for someone who runs one scenario after another. They are
  then theirs to remove.
"""
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import threading
from pathlib import Path

from support.cleanup import quietly

NAMESPACE = "academia-ci"
VARIABLE = {None: "ACADEMIA_IMAGE", "cuda": "ACADEMIA_CUDA_IMAGE"}
NAMED = {None: "the image", "cuda": "the CUDA image"}
CHUNK = 1 << 20
CTR_WAIT = 120
PREFIX = "roots-"


class Missing(AssertionError):
    """What the scenario needs is not there: it fails, and does not error."""


def namespace():
    got = os.environ.get("ACADEMIA_NAMESPACE") or NAMESPACE
    if got == "drome":
        raise Missing("ACADEMIA_NAMESPACE is drome, which holds what drome's own suite runs: no test runs there")
    return got


def ctr(*args, ns=None, timeout=CTR_WAIT, check=True):
    """`ctr` run to its end in the image's namespace, or in `ns`."""
    if shutil.which("ctr") is None:
        raise Missing("there is no ctr on this host, so no image of academia can be run here")
    try:
        r = subprocess.run(["ctr", "-n", ns or namespace(), *map(str, args)], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Missing(f"`ctr {' '.join(map(str, args[:3]))}` did not run to its end: {e}") from None
    if check and r.returncode != 0:
        raise Missing(f"`ctr {' '.join(map(str, args[:3]))}` exited {r.returncode}: "
                      f"{(r.stderr or r.stdout).strip()[-600:]}")
    return r


def listed(text):
    """{reference: digest} of what `ctr images ls` printed."""
    out = {}
    for line in text.splitlines():
        cols = line.split()
        digest = next((c for c in cols[1:] if c.startswith("sha256:")), None)
        if digest:
            out[cols[0]] = digest
    return out


def images(ns=None):
    return listed(ctr("images", "ls", ns=ns).stdout)


def find(name, held):
    """(reference, digest) of the image called `name`, which an import may have qualified."""
    for ref, digest in held.items():
        if ref == name or ref.endswith("/" + name):
            return ref, digest
    return None


def blob(digest, ns=None):
    """The bytes of a blob small enough to hold: a manifest, an index, a config."""
    try:
        r = subprocess.run(["ctr", "-n", ns or namespace(), "content", "get", digest],
                           stdin=subprocess.DEVNULL, capture_output=True, timeout=CTR_WAIT)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Missing(f"`ctr content get {digest[:19]}` did not run to its end: {e}") from None
    if r.returncode != 0:
        raise Missing(f"containerd holds no content {digest}: {r.stderr.decode('utf-8', 'replace')[-300:]}")
    return r.stdout


def manifest_of(doc, read):
    """The manifest for linux/amd64 of `doc`, a manifest or an index of them."""
    if "manifests" not in doc:
        return doc
    for entry in doc["manifests"]:
        if (entry.get("platform") or {}).get("architecture") in ("amd64", None):
            return manifest_of(json.loads(read(entry["digest"])), read)
    raise Missing(f"the image has no manifest for linux/amd64: {json.dumps(doc)[:300]}")


class Image:
    def __init__(self, variant=None):
        self.variant, self.what = variant, NAMED[variant]
        name = os.environ.get(VARIABLE[variant])
        if not name:
            raise Missing(f"{self.what} is not there: {VARIABLE[variant]} names none, so there is nothing to test")
        got = find(name, images())
        if not got:
            raise Missing(f"{self.what} is not there: the namespace {namespace()} holds no image {name}")
        self.name, (self.ref, self.digest) = name, got
        self.manifest = manifest_of(json.loads(blob(self.digest)), blob)
        self.config = json.loads(blob(self.manifest["config"]["digest"]))

    def settings(self):
        return self.config.get("config") or {}

    def env(self):
        return list(self.settings().get("Env") or [])

    def labels(self):
        return dict(self.settings().get("Labels") or {})

    def layers(self):
        return self.manifest["layers"]

    def root(self):
        """The folder the image's layers are unpacked in."""
        return unpacked(self)


_images = {}


def image(variant=None):
    """The image under test, or its variant, looked up once for each run."""
    if variant not in _images:
        _images[variant] = Image(variant)
    return _images[variant]


# --- a layer, read


class Stream:
    """A layer decompressed by its media type as it is read: `read(n)`, then `end()`, which fails
    when the layer could not be read whole."""

    def __init__(self, layer, source):
        """`source` is the command that writes the layer as it is stored."""
        kind = layer.get("mediaType") or ""
        self.what = f"the layer {layer['digest'][:19]}, {kind}"
        program = ["zstd", "-dc"] if kind.endswith("+zstd") else ["gzip", "-dc"] if "gzip" in kind else ["cat"]
        if shutil.which(program[0]) is None:
            raise Missing(f"this host has no {program[0]} to read {self.what}")
        self.said = []
        try:
            self.source = subprocess.Popen(source, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                           stderr=subprocess.DEVNULL)
            self.out = subprocess.Popen(program, stdin=self.source.stdout, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE)
        except OSError as e:
            raise Missing(f"{self.what} could not be read: {e}") from None
        self.source.stdout.close()
        self.reader = threading.Thread(target=lambda: self.said.append(self.out.stderr.read()), daemon=True)
        self.reader.start()

    def read(self, n=-1):
        return self.out.stdout.read(n)

    def end(self):
        while self.out.stdout.read(CHUNK):
            pass
        codes = self.out.wait(), self.source.wait()
        self.reader.join(5)
        if any(codes):
            raise Missing(f"{self.what} could not be read whole: its programs exited {codes}: "
                          f"{b''.join(self.said)[-300:]!r}")

    def stop(self):
        for p in (self.out, self.source):
            if p.poll() is None:
                p.kill()
            p.wait()


def stream(layer):
    return Stream(layer, ["ctr", "-n", namespace(), "content", "get", layer["digest"]])


def diff_id(layer, opened=None):
    """The SHA-256 of the layer decompressed, as `rootfs.diff_ids` gives it."""
    s = opened or stream(layer)
    h = hashlib.sha256()
    try:
        while chunk := s.read(CHUNK):
            h.update(chunk)
        s.end()
    finally:
        s.stop()
    return "sha256:" + h.hexdigest()


# --- the layers, unpacked


def remove(path):
    """`path` gone, whatever it is and whatever the modes of its folders."""
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        for folder, _, _ in os.walk(path):
            os.chmod(folder, 0o755)
        shutil.rmtree(path)


def inside(root, name):
    """`name` of a layer as a path under `root`; an absolute name or one with `..` is refused."""
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if ".." in parts:
        raise Missing(f"a layer of the image names the path {name!r}")
    return root.joinpath(*parts) if parts else None


def whiten(path, fresh):
    """`path` removed, but for what is `fresh`, of the whiteout's own layer: in a folder that layer
    has written, what the layers below put there goes, at any depth."""
    if path not in fresh:
        remove(path)
    elif path.is_dir() and not path.is_symlink():
        for p in list(path.iterdir()):
            whiten(p, fresh)


def apply(tar, root):
    """One layer put down onto `root`. A whiteout removes what the layers below put there, and
    nothing of its own layer's, whichever comes first in it; devices are left out."""
    fresh = set()
    for m in tar:
        path = inside(root, m.name)
        if path is None:
            continue
        if path.name == ".wh..wh..opq":
            if path.parent.is_dir():
                for p in list(path.parent.iterdir()):
                    whiten(p, fresh)
            continue
        if path.name.startswith(".wh."):
            whiten(path.parent / path.name[4:], fresh)
            continue
        if m.ischr() or m.isblk() or m.isfifo():
            continue
        if (path.exists() or path.is_symlink()) and not (m.isdir() and path.is_dir() and not path.is_symlink()):
            remove(path)
        # Owned by the test's own user and writable by it, so that a later layer can replace it
        # and the folder can be removed. No set-user bits: the files are not root's here.
        m.uid, m.gid, m.uname, m.gname = os.getuid(), os.getgid(), "", ""
        m.mode = (m.mode | (0o700 if m.isdir() else 0o200)) & 0o777
        if m.islnk():
            m.linkname = str(inside(root, m.linkname).relative_to(root))
        tar.extract(m, root, filter="fully_trusted")
        fresh.add(path)
        # A folder above it that only this layer names is this layer's too.
        for up in path.parents:
            if up == root or up in fresh:
                break
            fresh.add(up)


def unpack(layers, root, opened=stream):
    for layer in layers:
        s = opened(layer)
        try:
            with tarfile.open(fileobj=s, mode="r|") as tar:
                apply(tar, root)
            s.end()
        except tarfile.TarError as e:
            raise Missing(f"{s.what} is no tar: {e}") from None
        finally:
            s.stop()


_roots = {}
_failed = {}        # an image's digest: why it could not be unpacked, in this run
_own = None


def base():
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "academia-test"


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def prune(folder):
    """The roots of runs that were killed before they removed their own."""
    for p in folder.glob(PREFIX + "*"):
        pid = p.name[len(PREFIX):]
        if pid.isdigit() and not alive(int(pid)):
            remove(p)


def where():
    """The folder this run keeps its roots in."""
    global _own
    kept = os.environ.get("ACADEMIA_TEST_ROOTS")
    if kept:
        return Path(kept)
    if _own is None:
        folder = base()
        folder.mkdir(parents=True, exist_ok=True)
        prune(folder)
        _own = folder / f"{PREFIX}{os.getpid()}"
    return _own


def make_root(img):
    folder = where()
    folder.mkdir(parents=True, exist_ok=True)
    root = folder / img.digest.split(":", 1)[1][:24]
    if not root.is_dir():
        # Made under another name, so that a root that is there is whole.
        part = folder / f".{root.name}.{os.getpid()}"
        part.mkdir()
        try:
            unpack(img.layers(), part)
            try:
                part.rename(root)
            except OSError:
                if not root.is_dir():     # another run made it meanwhile
                    raise
        finally:
            quietly(lambda: remove(part))
    return root


def unpacked(img):
    """The image's root. An unpacking that failed is not tried again in this run: where it filled
    the disk, each scenario would fill it again."""
    if img.digest not in _roots:
        if img.digest not in _failed:
            try:
                _roots[img.digest] = make_root(img)
                return _roots[img.digest]
            except (Missing, OSError) as e:
                _failed[img.digest] = f"{img.what} could not be unpacked: {type(e).__name__}: {e}"
        raise Missing(_failed[img.digest])
    return _roots[img.digest]


def forget():
    """The end of the run: its own roots are removed."""
    global _own
    _roots.clear()
    _failed.clear()
    _images.clear()
    if _own is not None:
        remove(_own)
        _own = None
