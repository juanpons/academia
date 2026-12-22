"""Builds academia's image from its Containerfile with no image builder, and imports it into a
namespace of containerd (FUNCTIONAL-SPECS.md, part 4).

    python3 build.py [--variant cuda] [--namespace NS] [--tag T] [--archive FILE] [--no-import]

Run from the repository's root, which is the build context, by a user in the group `containerd`;
it needs no root and no GPU. It builds `Containerfile`, or with `--variant cuda` that of `cuda/`,
and imports the image into the namespace NS, `drome` where none is named, as `academia:<T>`, T
being pyproject.toml's version, with `-cuda` after it for that variant, where no tag is given
(FS-54). `--archive` also keeps the image as an OCI archive, for `ctr images import` on another
host, and `--no-import` imports nothing (FS-55). Its last line is the image's digest, alone.

It understands FROM, ARG, ENV, RUN, COPY and WORKDIR:

- **The base** is pulled by containerd into NS, where it is not there already, exported, and its
  layers unpacked into a folder of the user's own, whiteouts applied. It stays in NS: nothing
  shows that no other program pulled it there meanwhile, and uses it.
- **Each RUN** runs in that folder with `ctr run --rootfs`, on the host's network with its
  resolv.conf, as the image's root; what it wrote is handed back to the user before it ends, so
  the next step and the cache can read and remove it. One that fails, takes too long, or is
  running as the build is stopped has its container ended and its files handed back then. A COPY
  before the last RUN is copied into the folder.
- **Everything up to the last RUN is one layer**, written from the folder with every file owned by
  root, and kept in the cache under the hash of those instructions and the files they copy, so a
  build that changes none of them reuses it. Builds of one hash wait for each other; each writes a
  folder of its own, whose `layer.json`, written last, says it is whole, and removes no other's:
  one left by a build that was killed is never used, and is named, to be removed by hand.
  **Each COPY after the last RUN** is a layer of its own.
- **Every layer is stored compressed with zstd** at level 3 (FS-56, FS-57), its descriptor's
  media type `application/vnd.oci.image.layer.v1.tar+zstd`, its digest and size the compressed
  blob's, and the config's `rootfs.diff_ids` the digests of the tars before compression. The kept
  layer is kept compressed, so a build that reuses it does not compress it again. It needs the
  host's `zstd`.
- **Its labels** name its GPU backend, its user space and its probe (FS-58), the versions read from
  the kept layer: `libze1` and `libze-intel-gpu1` from its `var/lib/dpkg/status`, or
  `nvidia-cuda-runtime` from the METADATA in its venv.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path

# The namespace of containerd everything is done in; main() sets the one it is given.
NAMESPACE = "drome"
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "academia-build"
LAYER = "application/vnd.oci.image.layer.v1.tar"
ZSTD = LAYER + "+zstd"
ZSTD_LEVEL = 3
MANIFEST = "application/vnd.oci.image.manifest.v1+json"
CONFIG = "application/vnd.oci.image.config.v1+json"
RUN_TIMEOUT = 3 * 3600
# What handing back what a step wrote may take, and each command that ends a container.
BACK_TIMEOUT, END_TIMEOUT = 600, 60
# The folders a container of this build may still run in: none of them is removed.
IN_USE = set()


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ctr(*args, timeout=3600, check=True, capture=True):
    r = subprocess.run(["ctr", "-n", NAMESPACE, *args], capture_output=capture, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise SystemExit(f"ctr {' '.join(args[:3])} failed: {((r.stderr or '') + (r.stdout or '')).strip()[-2000:]}")
    return r


# --- the Containerfile


def instructions(text):
    """[(KEYWORD, argument)] of a Containerfile: comments dropped, continued lines joined."""
    out, line = [], ""
    for raw in text.splitlines():
        s = raw.strip()
        if not line and (not s or s.startswith("#")):
            continue
        if s.startswith("#"):
            continue
        if s.endswith("\\"):
            line += s[:-1] + " "
            continue
        line += s
        word, _, rest = line.partition(" ")
        out.append((word.upper(), rest.strip()))
        line = ""
    if line:
        raise SystemExit(f"the Containerfile ends inside a continued line: {line[:80]}")
    return out


def substitute(text, args):
    return re.sub(r"\$\{(\w+)\}", lambda m: args.get(m.group(1), m.group(0)), text)


def version(context):
    import tomllib
    return tomllib.loads((context / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def image_name(context, variant=None, tag=None):
    """`academia:<tag>`: a tag given is the whole tag (FS-54)."""
    return f"academia:{tag or version(context) + (f'-{variant}' if variant else '')}"


# --- layers


def remove(path):
    """`path` removed, whatever the modes of the user's folders in it. One of another user's is left
    as it is: its modes are not the user's to change, and what it holds may keep it there."""
    def open_up(folder):
        if not hasattr(os, "getuid") or os.lstat(folder).st_uid == os.getuid():
            os.chmod(folder, 0o755)

    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        open_up(path)
        # Each folder's own are opened before they are gone into.
        for folder, inner, _ in os.walk(path):
            for d in (os.path.join(folder, name) for name in inner):
                if not os.path.islink(d):
                    open_up(d)
        shutil.rmtree(path)


def apply_layer(fileobj, root):
    """One layer unpacked onto `root`: whiteouts remove, device nodes are skipped, and every file
    is the user's, writable, so a later layer or step can replace it."""
    fresh = set()
    with tarfile.open(fileobj=fileobj, mode="r|*") as t:
        for m in t:
            name = m.name.lstrip("./").rstrip("/")
            if not name:
                continue
            path = root / name
            base = path.name
            if base == ".wh..wh..opq":
                for p in path.parent.iterdir():
                    if p not in fresh:
                        remove(p)
                continue
            if base.startswith(".wh."):
                remove(path.parent / base[4:])
                continue
            if m.ischr() or m.isblk() or m.isfifo():
                continue
            if path.exists() or path.is_symlink():
                if not (m.isdir() and path.is_dir() and not path.is_symlink()):
                    remove(path)
            m.uid, m.gid = os.getuid(), os.getgid()
            m.mode = (m.mode | 0o200) & 0o7777
            if m.islnk():
                m.linkname = m.linkname.lstrip("./")
            t.extract(m, root, set_attrs=True, filter="fully_trusted")
            fresh.add(path)


class Hashing:
    """A file written through, its SHA-256 and size kept as it goes."""

    def __init__(self, path):
        self.f, self.h, self.n = open(path, "wb"), hashlib.sha256(), 0

    def write(self, b):
        self.h.update(b)
        self.n += len(b)
        return self.f.write(b)

    def tell(self):
        return self.n

    def close(self):
        self.f.close()


def as_root(info):
    info.uid = info.gid = 0
    info.uname = info.gname = "root"
    return info


def folder_layer(root, out):
    """The whole folder `root` as one layer at `out`, every entry root's: its descriptor."""
    sink = Hashing(out)
    with tarfile.open(fileobj=sink, mode="w", format=tarfile.PAX_FORMAT) as t:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            rel = os.path.relpath(dirpath, root)
            for name in sorted(dirnames) + sorted(filenames):
                path = os.path.join(dirpath, name)
                arc = name if rel == "." else f"{rel}/{name}"
                if rel == "tmp" or arc.startswith("tmp/"):
                    continue
                info = t.gettarinfo(path, arcname=arc)
                if info is None or info.ischr() or info.isblk() or info.isfifo():
                    continue
                as_root(info)
                if info.isreg():
                    with open(path, "rb") as f:
                        t.addfile(info, f)
                else:
                    t.addfile(info)
    sink.close()
    return {"mediaType": LAYER, "digest": "sha256:" + sink.h.hexdigest(), "size": sink.n}


def compressed(tar):
    """The layer tar at `tar` compressed with zstd beside it, and the tar removed: (its descriptor,
    the compressed blob's path, the tar's digest, its diff id)."""
    tar = Path(tar)
    h = hashlib.sha256()
    with open(tar, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    out = tar.with_name(tar.name + ".zst")
    r = subprocess.run(["zstd", f"-{ZSTD_LEVEL}", "-T0", "-q", "-f", "-o", str(out), str(tar)], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"zstd of {tar.name} failed: {(r.stderr or r.stdout).strip()[-1000:]}")
    sink = hashlib.sha256()
    with open(out, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sink.update(chunk)
    tar.unlink()
    return {"mediaType": ZSTD, "digest": "sha256:" + sink.hexdigest(), "size": out.stat().st_size}, out, "sha256:" + h.hexdigest()


def files_of(context, src):
    """(path, relative name) of every file and folder of `src`, a path in the build context."""
    p = (context / src).resolve()
    if not p.exists():
        raise SystemExit(f"COPY {src}: no such file in the build context {context}")
    if p.is_file():
        return [(p, None)]
    out = []
    for q in sorted(p.rglob("*")):
        if "__pycache__" in q.parts:
            continue
        out.append((q, q.relative_to(p).as_posix()))
    return out


def copy_layer(context, src, dst, out):
    """A COPY as a layer at `out`, root's, with the folders above `dst`: its descriptor."""
    sink = Hashing(out)
    dst = dst.rstrip("/")
    with tarfile.open(fileobj=sink, mode="w", format=tarfile.PAX_FORMAT) as t:
        parents = Path(dst.lstrip("/")).parents
        for parent in reversed([p for p in parents if str(p) != "."]):
            info = as_root(tarfile.TarInfo(parent.as_posix()))
            info.type, info.mode = tarfile.DIRTYPE, 0o755
            t.addfile(info)
        for path, rel in files_of(context, src):
            arc = dst.lstrip("/") + ("" if rel is None else "/" + rel)
            info = as_root(t.gettarinfo(str(path), arcname=arc))
            if info.isdir():
                info.mode = 0o755
                t.addfile(info)
            elif info.isreg():
                info.mode = 0o755 if os.access(path, os.X_OK) else 0o644
                with open(path, "rb") as f:
                    t.addfile(info, f)
    sink.close()
    return {"mediaType": LAYER, "digest": "sha256:" + sink.h.hexdigest(), "size": sink.n}


def copy_into(context, src, dst, root):
    """A COPY before the last RUN, into the folder."""
    target = root / dst.lstrip("/")
    for path, rel in files_of(context, src):
        to = target if rel is None else target / rel
        if path.is_dir():
            to.mkdir(parents=True, exist_ok=True)
        else:
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, to)
            to.chmod(0o755 if os.access(path, os.X_OK) else 0o644)


# --- the base, and the steps that run in it


def manifest_of(t):
    def blob(digest):
        return t.extractfile(f"blobs/sha256/{digest.split(':', 1)[1]}")
    index = json.load(t.extractfile("index.json"))
    doc = json.load(blob(index["manifests"][0]["digest"]))
    if "manifests" in doc:
        entry = next(m for m in doc["manifests"] if (m.get("platform") or {}).get("architecture") == "amd64")
        doc = json.load(blob(entry["digest"]))
    return doc, json.load(blob(doc["config"]["digest"])), blob


def base(ref, root, work):
    """The base image `ref` pulled if containerd lacks it, and unpacked into `root`: its config. It
    is never removed, by this build or by another that uses it meanwhile."""
    archive = work / "base.tar"
    if ref not in ctr("images", "ls", "-q").stdout.split():
        say(f"pulling {ref}, which stays in the namespace {NAMESPACE}")
        ctr("images", "pull", "--platform", "linux/amd64", ref, timeout=3600)
    ctr("images", "export", "--platform", "linux/amd64", str(archive), ref)
    root.mkdir(parents=True)
    with tarfile.open(archive) as t:
        manifest, config, blob = manifest_of(t)
        for layer in manifest["layers"]:
            apply_layer(blob(layer["digest"]), root)
    archive.unlink()
    return config


def give_back():
    """The shell command, run as a container's root, that hands what it wrote back to the user, and
    leaves its folders writable by them. /tmp is a mount, which -xdev may not go into."""
    uid, gid = os.getuid(), os.getgid()
    return (f"find / /tmp -xdev -path /etc/resolv.conf -prune -o \\( ! -user {uid} -o ! -group {gid} \\) "
            f"-exec chown -h {uid}:{gid} {{}} + ; find / /tmp -xdev -path /etc/resolv.conf -prune -o -type d "
            f"! -perm -u+w -exec chmod u+w {{}} +")


def end_container(cid):
    """This build's own container `cid` ended and removed, where it is still there: whether it is
    gone."""
    try:
        for args in (("tasks", "kill", "-s", "SIGKILL", cid), ("tasks", "rm", "-f", cid), ("containers", "rm", cid)):
            ctr(*args, check=False, timeout=END_TIMEOUT)
        left = ctr("containers", "ls", "-q", check=False, timeout=END_TIMEOUT)
        return left.returncode == 0 and cid not in left.stdout.split()
    except subprocess.TimeoutExpired:
        return False


def run_step(root, command, env, cwd, n):
    """A RUN in the folder `root`, as the image's root, on the host's network."""
    # The process's number, by which its containers are known, and a part no other build has.
    cid = f"academia-build-{os.getpid()}-{n}-{uuid.uuid4().hex[:12]}"
    tmp = Path(tempfile.mkdtemp(prefix="academia-run-"))
    tmp.chmod(0o1777)
    fifo = Path(str(tmp) + "-fifo")
    fifo.mkdir(mode=0o700)
    script = f"set -e\ncd {shlex.quote(cwd)}\n{command}\n"
    wrapped = f"( {script} ); s=$?; {give_back()}; exit $s"
    resolv = root / "etc" / "resolv.conf"
    if resolv.is_symlink():
        resolv.unlink()
    if not resolv.exists():
        resolv.touch()

    def container(name, shell, env, timeout):
        args = ["run", "--rm", "--rootfs", "--net-host", "--cwd", "/", "--fifo-dir", str(fifo)]
        for e in env:
            args += ["--env", e]
        for src, dst, mode in ((str(tmp), "/tmp", "rw"), ("/etc/resolv.conf", "/etc/resolv.conf", "ro")):
            args += ["--mount", f"type=bind,src={src},dst={dst},options=rbind:{mode}"]
        return ctr(*args, str(root), name, "/bin/sh", "-c", shell, timeout=timeout, check=False, capture=False)

    say(f"RUN {command[:150]}")
    r = None
    try:
        r = container(cid, wrapped, env, RUN_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"RUN did not end in {RUN_TIMEOUT} s: {command[:300]}") from None
    finally:
        # One that did not end well may go on without its client, and may not have handed back
        # what it wrote. Nothing is handed back under a container that still runs.
        if r is None or r.returncode != 0:
            IN_USE.add(root)
            back = cid + "-back"
            if end_container(cid):
                try:
                    container(back, give_back(), [], BACK_TIMEOUT)
                except subprocess.TimeoutExpired:
                    say(f"what the step wrote could not be handed back in {BACK_TIMEOUT} s")
                if end_container(back):
                    IN_USE.discard(root)
            if root in IN_USE:
                say(f"the container {cid} or {back} of the namespace {NAMESPACE} could not be removed: {root}, {tmp} "
                    f"and {fifo} are left as they are")
        if root not in IN_USE:
            subprocess.run(["rm", "-rf", str(tmp), str(fifo)], capture_output=True)
    if r.returncode != 0:
        raise SystemExit(f"RUN exited {r.returncode}: {command[:300]}")


# The Debian packages of the GPU user space whose versions the XPU image's label names (FS-58),
# and the Python distribution the CUDA image's names.
LEVEL_ZERO, COMPUTE_RUNTIME = "libze1", "libze-intel-gpu1"
CUDA_RUNTIME = "nvidia-cuda-runtime"
DPKG_STATUS = "var/lib/dpkg/status"
# The variants beside the XPU image, each a folder beside this file with its own Containerfile, its
# image named academia:<version>-<variant> where no tag is given.
VARIANTS = ("cuda",)


def installed(status):
    """{package: version} of every package dpkg's `status` text lists as installed."""
    found = {}
    for block in status.split("\n\n"):
        fields = dict(l.split(": ", 1) for l in block.splitlines() if ": " in l and not l.startswith(" "))
        if fields.get("Status", "").endswith(" installed") and "Package" in fields:
            found[fields["Package"]] = fields.get("Version", "?")
    return found


def normalised(name):
    """A Python distribution's name as Python compares them."""
    return re.sub(r"[-_.]+", "-", name).lower()


def dist_versions(metadatas):
    """{normalised name: version} of the Python distributions whose METADATA texts `metadatas` are."""
    found = {}
    for text in metadatas:
        head = text.split("\n\n", 1)[0]
        fields = dict(l.split(": ", 1) for l in head.splitlines() if ": " in l)
        if "Name" in fields:
            found[normalised(fields["Name"])] = fields.get("Version", "?")
    return found


def cuda_versions(metadatas):
    """The CUDA image's GPU user space: the version of the distribution nvidia-cuda-runtime in its
    venv, as its METADATA says (FS-52); the build stops if it is not installed."""
    found = dist_versions(metadatas)
    if normalised(CUDA_RUNTIME) not in found:
        raise SystemExit(f"the image's /opt/academia/venv has no {CUDA_RUNTIME} installed, which its label names")
    return {CUDA_RUNTIME: found[normalised(CUDA_RUNTIME)]}


def root_metadatas(root):
    """The METADATA texts of every distribution in the built root's academia venv."""
    return [m.read_text(encoding="utf-8", errors="replace")
            for m in (root / "opt" / "academia" / "venv" / "lib").glob("python*/site-packages/*.dist-info/METADATA")]


def gpu_versions(status):
    """The versions of the GPU user space's packages in dpkg's `status` text; the build stops if
    one is not installed, since the image's label must name it."""
    found = installed(status)
    missing = [p for p in (LEVEL_ZERO, COMPUTE_RUNTIME) if p not in found]
    if missing:
        raise SystemExit(f"the image's {DPKG_STATUS} has no {' or '.join(missing)} installed, which its label names")
    return {p: found[p] for p in (LEVEL_ZERO, COMPUTE_RUNTIME)}


def gpu_labels(versions):
    """The image's GPU labels: the XPU image's (FS-58), or the CUDA image's (FS-52)."""
    if CUDA_RUNTIME in versions:
        return {"org.drome.gpu.backend": "cuda",
                "org.drome.gpu.userspace": f"cuda-runtime {versions[CUDA_RUNTIME]}",
                "org.drome.gpu.probe": json.dumps(["academia", "probe"])}
    return {"org.drome.gpu.backend": "xpu",
            "org.drome.gpu.userspace": f"level-zero {versions[LEVEL_ZERO]}; compute-runtime {versions[COMPUTE_RUNTIME]}",
            "org.drome.gpu.probe": json.dumps(["academia", "probe"])}


def contents(root, args):
    """What the kept layer installed, one line each, sorted: every Debian package and its version,
    every Python distribution in academia's venv and its version, and the llama.cpp tag. Two builds
    of the same recipe differ in their digests, since files carry the time they were installed;
    this is what says whether they hold the same software."""
    lines = []
    status = root / "var" / "lib" / "dpkg" / "status"
    if status.is_file():
        for package, v in installed(status.read_text(encoding="utf-8", errors="replace")).items():
            lines.append(f"deb {package} {v}")
    for meta in sorted((root / "opt" / "academia" / "venv" / "lib").glob("python*/site-packages/*.dist-info/METADATA")):
        fields = dict(l.split(": ", 1) for l in meta.read_text(encoding="utf-8", errors="replace").splitlines()[:20] if ": " in l)
        lines.append(f"pip {fields.get('Name', meta.parent.name)} {fields.get('Version', '?')}")
    lines.append(f"llama.cpp {args.get('LLAMA_CPP', '?')}")
    return "\n".join(sorted(lines)) + "\n"


# --- the image


def oci_archive(out, name, config, layers, files):
    """The OCI archive at `out` of `config` and `layers`, each blob from `files[digest]`."""
    cfg = json.dumps(config, sort_keys=True).encode()
    cfg_desc = {"mediaType": CONFIG, "digest": "sha256:" + hashlib.sha256(cfg).hexdigest(), "size": len(cfg)}
    man = json.dumps({"schemaVersion": 2, "mediaType": MANIFEST, "config": cfg_desc, "layers": layers},
                     sort_keys=True).encode()
    mdigest = "sha256:" + hashlib.sha256(man).hexdigest()
    index = {"schemaVersion": 2, "manifests": [{
        "mediaType": MANIFEST, "digest": mdigest, "size": len(man),
        "platform": {"architecture": "amd64", "os": "linux"},
        "annotations": {"io.containerd.image.name": name, "org.opencontainers.image.ref.name": name}}]}
    with tarfile.open(out, "w") as t:
        def put(fname, data):
            info = tarfile.TarInfo(fname)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        put("oci-layout", b'{"imageLayoutVersion":"1.0.0"}')
        put("index.json", json.dumps(index).encode())
        put(f"blobs/sha256/{mdigest.split(':')[1]}", man)
        put(f"blobs/sha256/{cfg_desc['digest'].split(':')[1]}", cfg)
        for layer in layers:
            t.add(str(files[layer["digest"]]), arcname=f"blobs/sha256/{layer['digest'].split(':')[1]}")
    return mdigest


@contextlib.contextmanager
def locked(key):
    """Held by one build of the layer `key` at a time, of the user's; the system lets go of it when
    the build ends, however it ends."""
    import fcntl
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE / f".{key}.lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            say(f"waiting for another build of the layer {key}")
            fcntl.flock(f, fcntl.LOCK_EX)
        yield


def kept_layer(key):
    """(the folder, what its layer.json says) of a whole layer kept under `key`, or None."""
    left = []
    for folder in (CACHE / key, *sorted(CACHE.glob(key + ".*"))):
        if not folder.is_dir():
            continue
        try:
            saved = json.loads((folder / "layer.json").read_text())
            if {"layer", "diffId", "gpuVersions", "config", "env", "cwd"} <= set(saved) and (
                    folder / "layer.tar.zst").is_file():
                return folder, saved
        except (OSError, ValueError):
            pass
        left.append(folder)
    for folder in left:
        say(f"not used, left by a build that did not end: {folder}")
    return None


def make_layer(context, steps, variant, key):
    """The layer of `steps` made in a folder of this build's own, as kept_layer gives it."""
    kept = CACHE / f"{key}.{uuid.uuid4().hex[:12]}"
    kept.mkdir()
    root = kept / "rootfs"
    work = Path(tempfile.mkdtemp(prefix="academia-build-", dir=CACHE))
    config, args, env, cwd = None, {}, [], "/"
    try:
        for n, (k, v) in enumerate(steps):
            v = substitute(v, args)
            if k == "FROM":
                config = base(v, root, work)
                env = list((config.get("config") or {}).get("Env") or [])
            elif k == "ARG":
                name, _, default = v.partition("=")
                args[name] = default
            elif k == "ENV":
                name, _, value = v.partition("=")
                env = [e for e in env if not e.startswith(name + "=")] + [f"{name}={value}"]
            elif k == "WORKDIR":
                cwd = v
                (root / v.lstrip("/")).mkdir(parents=True, exist_ok=True)
            elif k == "COPY":
                src, dst = v.split()
                copy_into(context, src, dst, root)
            elif k == "RUN":
                run_step(root, v, env + [f"{a}={b}" for a, b in args.items()], cwd, n)
            else:
                raise SystemExit(f"build.py does not understand {k}")
        say("writing the kept layer")
        folder_layer(root, kept / "layer.tar")
        (kept / "contents.txt").write_text(contents(root, args), encoding="utf-8")
        status = root / DPKG_STATUS
        if variant == "cuda":
            versions = cuda_versions(root_metadatas(root))
        else:
            versions = gpu_versions(status.read_text(encoding="utf-8", errors="replace") if status.is_file() else "")
        remove(root)
        say("compressing the kept layer with zstd")
        layer, _, diff_id = compressed(kept / "layer.tar")
        saved = {"config": config, "env": env, "cwd": cwd, "layer": layer, "diffId": diff_id, "gpuVersions": versions}
        # Last, and whole: what says the folder is.
        part = kept / ".layer.json.part"
        part.write_text(json.dumps(saved))
        os.replace(part, kept / "layer.json")
        return kept, saved
    except BaseException:
        if root not in IN_USE:
            try:
                remove(kept)
            except OSError as e:
                say(f"{kept} could not be removed, and will not be used: {e}")
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)


def build(context, archive=None, do_import=True, variant=None, tag=None):
    # A variant's recipe is the Containerfile of its folder, cuda/Containerfile.
    recipe = (context / variant if variant else context) / "Containerfile"
    steps = instructions(recipe.read_text(encoding="utf-8"))
    if not steps or steps[0][0] != "FROM":
        raise SystemExit("the Containerfile does not begin with FROM")
    last_run = max(i for i, (k, _) in enumerate(steps) if k == "RUN")
    # What the kept layer depends on: its instructions and the files they copy.
    key, args = hashlib.sha256(), {}
    for k, v in steps[:last_run + 1]:
        key.update(f"{k} {v}\n".encode())
        if k == "ARG":
            name, _, default = substitute(v, args).partition("=")
            args[name] = default
        if k == "COPY":
            for path, rel in files_of(context, v.split()[0]):
                if path.is_file():
                    # The same text whatever line endings a clone gives it.
                    data = path.read_bytes().replace(b"\r\n", b"\n")
                    key.update(f"{rel} {hashlib.sha256(data).hexdigest()}\n".encode())
    key = key.hexdigest()[:24]
    with locked(key):
        found = kept_layer(key)
        if found:
            say(f"reusing the kept layer {key}")
        kept, saved = found or make_layer(context, steps[:last_run + 1], variant, key)
    # A whole layer's folder is only read from here on, by every build.
    config, env, cwd = saved["config"], saved["env"], saved["cwd"]
    say(f"the GPU user space: {saved['gpuVersions']}")
    listed = kept / "contents.txt"
    if listed.is_file():
        say(f"what the kept layer holds: {listed}, sha256 {hashlib.sha256(listed.read_bytes()).hexdigest()}")
    layers = [saved["layer"]]
    diff_ids = [saved["diffId"]]
    files = {saved["layer"]["digest"]: kept / "layer.tar.zst"}
    work = Path(tempfile.mkdtemp(prefix="academia-image-", dir=CACHE))
    try:
        for n, (k, v) in enumerate(steps[last_run + 1:]):
            v = substitute(v, args)
            if k == "COPY":
                src, dst = v.split()
                copy_layer(context, src, dst, work / f"copy-{n}.tar")
                desc, out, diff_id = compressed(work / f"copy-{n}.tar")
                layers.append(desc)
                diff_ids.append(diff_id)
                files[desc["digest"]] = out
            elif k == "ENV":
                name, _, value = v.partition("=")
                env = [e for e in env if not e.startswith(name + "=")] + [f"{name}={value}"]
            elif k == "WORKDIR":
                cwd = v
            else:
                raise SystemExit(f"{k} after the last RUN is not understood by build.py")
        name = image_name(context, variant, tag)
        config = dict(config)
        inner = dict(config.get("config") or {})
        inner.update({"Env": env, "WorkingDir": cwd})
        inner.pop("Cmd", None)
        inner.pop("Entrypoint", None)
        inner["Labels"] = dict(inner.get("Labels") or {}, **gpu_labels(saved["gpuVersions"]))
        config["config"] = inner
        # The digests of the layers before compression (FS-56).
        config["rootfs"] = {"type": "layers", "diff_ids": diff_ids}
        config["history"] = [{"created_by": f"academia build.py: {k} {v}"[:200]} for k, v in steps]
        config["architecture"], config["os"] = "amd64", "linux"
        out = Path(archive) if archive else work / "image.tar"
        say(f"writing {out}")
        # Beside it, and renamed once whole, so that a build that fails leaves what was there.
        part = out.with_name(f".{out.name}.{uuid.uuid4().hex}.part")
        try:
            digest = oci_archive(part, name, config, layers, files)
            os.replace(part, out)
        finally:
            part.unlink(missing_ok=True)
        if do_import:
            say(f"importing {name}")
            ctr("images", "import", "--no-unpack", str(out), timeout=3600)
        say(f"{name} is {digest}, {sum(l['size'] for l in layers) / 2**30:.2f} GiB")
        return name, digest
    finally:
        shutil.rmtree(work, ignore_errors=True)


def stopped(*_):
    """A SIGTERM: the build ends as it does at an error, removing what is its own, and another
    changes nothing meanwhile."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    sys.exit(143)


def main():
    global NAMESPACE
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--variant", choices=VARIANTS, help="build a variant's image from its folder's Containerfile: "
                                                       "cuda, academia:<version>-cuda, for NVIDIA's GPUs")
    p.add_argument("--namespace", metavar="NS", default=NAMESPACE,
                   help="the namespace of containerd it builds in and imports the image into (default %(default)s)")
    p.add_argument("--tag", metavar="T", help="the image's whole tag (default the version, and -cuda for that variant)")
    p.add_argument("--archive", metavar="FILE", help="also keep the image as an OCI archive here, to import it elsewhere")
    p.add_argument("--no-import", action="store_true", help="import the image into no namespace")
    a = p.parse_args()
    context = Path.cwd()
    missing = [n for n in ("Containerfile", "pyproject.toml") if not (context / n).is_file()]
    if missing:
        raise SystemExit(f"{context} is not the root of academia's repository: it holds no {' and no '.join(missing)}")
    NAMESPACE = a.namespace
    signal.signal(signal.SIGTERM, stopped)
    _, digest = build(context, a.archive, not a.no_import, a.variant, a.tag)
    # The last line, and nothing else on it: CI and a release read it (FS-54).
    print(digest, flush=True)


if __name__ == "__main__":
    sys.exit(main())
