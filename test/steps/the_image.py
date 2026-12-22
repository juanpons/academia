"""Part 4: what the image holds, how it is built and named, its probe and its commands.

- **The image's files** are those of its unpacked layers, and its installed packages those its
  `/var/lib/dpkg/status` gives as installed. `g++` is the package and any of its versions, such
  as `g++-13`; `cmake` likewise.
- **"academia" on its PATH** is an executable file `academia` in a folder of the PATH its config
  gives; a program named with no folder is an executable file of that name anywhere in it.
- **The SYCL build** is run with `LD_LIBRARY_PATH=/opt/academia/venv/lib` (FS-51), on the tiny
  model with a layer on the GPU, as `complete.cpp` takes it: `--gpu-layers`. `ldd`, run in a
  container of the image alone, can find a library nowhere but inside the image; the kernel's
  own `linux-vdso` is none.
- **The record of a build** is `ACADEMIA_BUILD_RECORD` ("The build's record"). The digest on a
  build's last line is the one `sha256:<hex>` there.
- **`build.py` in BS-68 and BS-69** is this repository's, run by this Python. BS-69's second
  namespace is the image's own with `-a` after it; the image it imports there is removed at
  the scenario's end. A tag of the first namespace, should `--no-import` import one, is too.
- **"Serves nothing"**: the command has exited, it wrote no line saying where it serves, and the
  port it was given, where it was given one, takes no connection.
"""
import json
import os
import re
import shlex
import socket
import sys
import tarfile
import tomllib
from pathlib import Path

from behave import given, then, when

from support import data, images, mcp, phrases, servers, weights
from support.commands import BUILDS, host, run_validate
from support.containers import bind, run
from support.images import Missing, ctr, find, image, namespace
from support.outcomes import names_device, refuses
from support.phrases import quoted

ROOT = Path(__file__).resolve().parents[2]
SYCL_LIBRARIES = "LD_LIBRARY_PATH=/opt/academia/venv/lib"
BUILD_WAIT = 5400
REFUSED_WAIT = 60


# --- the image, read


def the(context):
    return context.world.noted("image")


@given("the image")
def the_image(context):
    context.world.note(image=image())


@given("the CUDA image")
def the_cuda_image(context):
    context.world.note(image=image("cuda"))


@when("its files and its package database are listed")
@when("its files, its package database and its config are read")
@when('its config and its "/var/lib/dpkg/status" are read')
@when('its config and the METADATA of "nvidia-cuda-runtime" in "/opt/academia/venv" are read')
@when("its files are listed and its config is read")
def files_read(context):
    context.world.note(root=the(context).root())


@when("its manifest and its config are read")
def manifest_read(context):
    img = the(context)
    assert img.layers() and img.config.get("rootfs"), f"the manifest is {mcp.short(img.manifest)}"


def walk(root):
    """Each file of the image as (its path in it, its name)."""
    for folder, dirs, names in os.walk(root):
        for name in [*names, *(d for d in dirs if os.path.islink(os.path.join(folder, d)))]:
            yield os.path.join(folder, name), name


def path_of(img):
    return next((e[5:] for e in img.env() if e.startswith("PATH=")), "").split(":")


def program(path):
    return os.path.isfile(path) and os.access(path, os.X_OK)


@then("it holds {names}")
def it_holds(context, names):
    img, root = the(context), context.world.noted("root")
    found = {}
    for path, name in walk(root):
        found.setdefault(name, []).append(path)
    missing = []
    for name in quoted(names):
        if name.startswith("/"):
            ok = (root / name.lstrip("/")).is_dir()
        elif name == "academia":
            ok = any(program(root / d.lstrip("/") / name) for d in path_of(img) if d)
        elif name.endswith(".py"):
            ok = name in found
        else:
            ok = any(program(p) for p in found.get(name, []))
        if not ok:
            missing.append(name)
    assert not missing, f"{img.what} does not hold {', '.join(missing)}"


def packages(root):
    """{package: version} of those installed."""
    try:
        text = (root / "var/lib/dpkg/status").read_text(encoding="utf-8")
    except OSError as e:
        raise AssertionError(f"the image's package database cannot be read: {e}") from None
    out = {}
    for entry in text.split("\n\n"):
        fields = dict(re.findall(r"^(Package|Status|Version): (.+)$", entry, re.M))
        if fields.get("Status", "").endswith(" installed"):
            out[fields["Package"]] = fields.get("Version", "")
    assert out, "the image's package database lists no installed package"
    return out


@then('"{a}" and "{b}" are installed')
def are_installed(context, a, b):
    got = packages(context.world.noted("root"))
    assert a in got and b in got, f"of {a} and {b}, installed are {[p for p in (a, b) if p in got]}"


@then('"cmake", "g++" and every "intel-oneapi-*" package are not installed')
def are_not_installed(context):
    found = [p for p in packages(context.world.noted("root"))
             if re.fullmatch(r"cmake|g\+\+(-.+)?|intel-oneapi-.*", p)]
    assert not found, f"these are installed: {found}"


@then('neither "{a}" nor "{b}" is installed')
def neither_installed(context, a, b):
    got = packages(context.world.noted("root"))
    assert a not in got and b not in got, f"of {a} and {b}, installed are {[p for p in (a, b) if p in got]}"


def metadata(root, name):
    """The METADATA of a distribution of the image's venv."""
    found = sorted((root / "opt/academia/venv").glob(
        f"lib/python*/site-packages/{name.replace('-', '_')}-*.dist-info/METADATA"))
    assert len(found) == 1, f"the venv holds {len(found)} distributions {name}"
    return found[0].read_text(encoding="utf-8")


@then('"{name}" is installed in "/opt/academia/venv"')
def installed_in_venv(context, name):
    metadata(context.world.noted("root"), name)


@then("no file is named {names}")
def no_file_named(context, names):
    patterns = [re.escape(n).replace(r"\*", ".*") for n in quoted(names)]
    root = context.world.noted("root")
    found = [os.path.relpath(path, root) for path, name in walk(root)
             if any(re.fullmatch(p, name) for p in patterns)]
    assert not found, f"the image holds {found[:10]}"


@then('its config\'s environment gives "{a}" and "{b}"')
def environment_gives(context, a, b):
    env = the(context).env()
    assert a in env and b in env, f"the config's environment is {env}"


@then('in a container of the image given no GPU, "ldd" finds inside the image every library "{name}" loads')
def ldd(context, name):
    ran = run(["/bin/sh", "-c", f'ldd "$(command -v {shlex.quote(name)})"'], env=[SYCL_LIBRARIES])
    lines = [line.strip() for line in ran.out.splitlines() if line.strip()]
    found = [m.group(1) for m in (re.search(r"(?:=> |^)(/\S+) \(0x", line) for line in lines) if m]
    lost = [line for line in lines if not re.search(r"(?:=> |^)/\S+ \(0x|^linux-vdso", line)]
    assert ran.status == 0 and found and not lost, f"ldd did not find {lost}: {ran.said()}"


@then('"{name}" run on the tiny model\'s model.gguf exits saying it finds no SYCL device')
def no_sycl_device(context, name):
    folder = context.world.folder()
    (folder / "model.gguf").write_bytes(weights.part(weights.members(data.packed()), "model.gguf"))
    ran = run([name, "-m", "/data/model.gguf", "--gpu-layers", "1"], [bind(folder, "/data", True)],
              env=[SYCL_LIBRARIES])
    assert ran.status != 0 and re.search(r"\bno sycl device", ran.out + ran.err, re.I), ran.said()


# --- its layers (BS-70, BS-71)


@then('every layer\'s mediaType is "{kind}"')
def layers_are(context, kind):
    got = [layer.get("mediaType") for layer in the(context).layers()]
    assert set(got) == {kind}, f"the layers' media types are {got}"


@then('each "rootfs.diff_ids" entry is the SHA-256 of its layer decompressed')
def diff_ids(context):
    img = the(context)
    want = img.config["rootfs"].get("diff_ids")
    got = [images.diff_id(layer) for layer in img.layers()]
    assert got == want, f"the layers decompressed are {got}, and the config gives {want}"


@then("the layers' sizes sum to less than {size:d} bytes")
def layers_sum(context, size):
    total = sum(layer["size"] for layer in the(context).layers())
    assert total < size, f"the layers' sizes sum to {total} bytes"


# --- its labels (BS-72, BS-73)

BACKEND, USERSPACE, PROBE = (f"org.drome.gpu.{n}" for n in ("backend", "userspace", "probe"))


def label(context, name, want):
    got = the(context).labels().get(name)
    assert got == want, f"the label {name} is {got!r}, not {want!r}"


@then('its label "org.drome.gpu.backend" is "{backend}"')
def backend_label(context, backend):
    label(context, BACKEND, backend)


@then('its label "org.drome.gpu.userspace" is "level-zero", the version of "{a}" in that file, "; compute-runtime", '
      'and the version of "{b}" there')
def xpu_userspace(context, a, b):
    got = packages(context.world.noted("root"))
    assert a in got and b in got, f"of {a} and {b}, installed are {[p for p in (a, b) if p in got]}"
    label(context, USERSPACE, f"level-zero {got[a]}; compute-runtime {got[b]}")


@then('its label "org.drome.gpu.userspace" is "cuda-runtime" and the version that METADATA gives')
def cuda_userspace(context):
    version = re.search(r"^Version: (\S+)$", metadata(context.world.noted("root"), "nvidia-cuda-runtime"), re.M)
    assert version, "its METADATA gives no version"
    label(context, USERSPACE, f"cuda-runtime {version.group(1)}")


@then('its label "org.drome.gpu.probe" is the JSON array {want}')
def probe_label(context, want):
    text = the(context).labels().get(PROBE)
    try:
        got = json.loads(text or "")
    except ValueError:
        got = None
    assert got == json.loads(want), f"the label {PROBE} is {text!r}"


@then('no other label\'s name begins "{prefix}"')
def no_other_label(context, prefix):
    found = [n for n in the(context).labels() if n.startswith(prefix) and n not in (BACKEND, USERSPACE, PROBE)]
    assert not found, f"the image has the labels {found}"


# --- its version (BS-67)


@given("the version that pyproject.toml gives at the commit")
def pyproject_version(context):
    doc = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    context.world.note(version=doc["project"]["version"])


@when('"academia --version" is run in a container of the image')
def run_version(context):
    context.world.note(ran=run(["academia", "--version"]))


@when('the client asks a server "server/discover"')
def discover(context):
    context.world.note(discovered=context.world.a_server().client().ask("server/discover"))


@then('the command prints "academia" and that version, and exits 0')
def prints_version(context):
    ran = context.world.noted("ran")
    assert ran.status == 0 and ran.out.strip() == f"academia {context.world.noted('version')}", ran.said()


@then("the server's version is that version")
def server_version(context):
    got = context.world.noted("discovered").ok()
    meta = got.get("_meta")
    info = (meta.get(mcp.MCP + "serverInfo") if isinstance(meta, dict) else None) or got.get("serverInfo")
    assert isinstance(info, dict) and info.get("version") == context.world.noted("version"), (
        f"server/discover was answered {mcp.short(got)}")


# --- its build (BS-68, BS-69)


def build(*args, cwd=ROOT, timeout=BUILD_WAIT):
    return host([sys.executable, str(ROOT / "build.py"), *args], timeout, containers=True, prefix=BUILDS, cwd=cwd)


def said(r):
    return f"build.py exited {r.returncode} and wrote {r.stdout[-800:]!r} and {r.stderr[-1200:]!r}"


def last_digest(text, what):
    last = (text.strip().splitlines() or [""])[-1]
    found = re.findall(r"\bsha256:[0-9a-f]{64}\b", last)
    assert len(found) == 1, f"the last line of {what} gives no one digest: {last!r}"
    return found[0]


@given("the image, and the record of its build")
def image_and_record(context):
    the_image(context)
    folder = os.environ.get("ACADEMIA_BUILD_RECORD")
    if not folder:
        raise Missing("there is no record of the image's build: ACADEMIA_BUILD_RECORD names no folder")
    try:
        context.world.note(before=(Path(folder) / "drome-before.txt").read_text(encoding="utf-8"),
                           log=(Path(folder) / "build.log").read_text(encoding="utf-8"))
    except OSError as e:
        raise Missing(f"the record of the image's build in {folder} cannot be read: {e}") from None


@when('the images of its namespace and of "drome" are listed')
def list_both(context):
    context.world.note(held=images.images(), after=images.images("drome"))


@when('"build.py" is run from the repository\'s "src" folder')
def build_from_src(context):
    # Should it build after all, it is into the image's namespace, never drome's.
    tag = f"{the(context).name.rsplit(':', 1)[1]}-src"
    context.world.note(tag=tag)
    context.world.note(built=build("--namespace", namespace(), "--tag", tag, "--no-import", cwd=ROOT / "src",
                                   timeout=REFUSED_WAIT))


@then("its namespace lists the image with the digest the build wrote on its last line")
def listed_digest(context):
    got = find(the(context).name, context.world.noted("held"))
    want = last_digest(context.world.noted("log"), "the build's output")
    assert got and got[1] == want, f"{namespace()} lists {got}, and the build wrote {want}"


def compared(listing):
    """Of `listing`, the images called `academia:` and the Containerfile's base."""
    base = re.search(r"^FROM (\S+)", (ROOT / "Containerfile").read_text(encoding="utf-8"), re.M).group(1)
    names = {base, base.split("@")[0]}
    return {ref: digest for ref, digest in listing.items()
            if re.search(r"(?:^|/)academia:", ref) or ref in names}


@then('"drome" lists the same "academia:" images and the same base image, with the same digests, as before the build')
def drome_unchanged(context):
    before = compared(images.listed(context.world.noted("before")))
    after = compared(context.world.noted("after"))
    assert before == after, f"drome listed {before} before the build, and lists {after}"


@then('the run from "src" exits non-zero, naming the folder')
def src_refused(context):
    r = context.world.noted("built")
    assert r.returncode != 0 and str(ROOT / "src") in r.stdout + r.stderr, said(r)


@when('build.py is run with "--namespace" its namespace, "--tag" its tag with "-a" after it, "--archive" a file and '
      '"--no-import"')
def build_archive(context):
    w = context.world
    name, tag = the(context).name.rsplit(":", 1)
    archive = w.folder() / "image.tar"
    w.note(new=f"{name}:{tag}-a", archive=archive)
    if find(w.noted("new"), images.images()):
        raise Missing(f"{namespace()} already holds {w.noted('new')}: it is not this scenario's to replace")
    w.at_close.append(lambda ns=namespace(): remove_image(w.noted("new"), ns))
    r = build("--namespace", namespace(), "--tag", f"{tag}-a", "--archive", str(archive), "--no-import")
    assert r.returncode == 0 and archive.is_file(), said(r)
    w.note(digest=last_digest(r.stdout, "the build's output"))


def remove_image(name, ns):
    got = find(name, images.images(ns))
    if got:
        ctr("images", "rm", got[0], ns=ns)


@when("the file is imported into a second namespace, the image's with \"-a\" after it")
def import_archive(context):
    w = context.world
    second = namespace() + "-a"
    w.at_close.append(lambda: remove_image(w.noted("new"), second))
    w.note(second=second)
    ctr("images", "import", "--no-unpack", w.noted("archive"), ns=second, timeout=1800)


@then("the image's namespace holds no image of the new tag")
def no_new_tag(context):
    got = find(context.world.noted("new"), images.images())
    assert not got, f"{namespace()} holds {got}"


@then("the file is an OCI archive whose index names the image of the new tag")
def archive_names(context):
    w = context.world
    try:
        with tarfile.open(w.noted("archive")) as tar:
            index, layout = (json.load(tar.extractfile(n)) for n in ("index.json", "oci-layout"))
    except (tarfile.TarError, KeyError, ValueError, OSError) as e:
        raise AssertionError(f"the file is no OCI archive: {type(e).__name__}: {e}") from None
    assert layout.get("imageLayoutVersion"), f"its oci-layout is {layout}"
    named = [v for m in index.get("manifests") or [] for v in (m.get("annotations") or {}).values()]
    new = w.noted("new")
    assert any(v == new or v.endswith("/" + new) for v in named), f"its index names {named}, not {new}"


@then("the image imported into the second namespace has the digest the build wrote")
def imported_digest(context):
    w = context.world
    got = find(w.noted("new"), images.images(w.noted("second")))
    assert got and got[1] == w.noted("digest"), f"{w.noted('second')} holds {got}; the build wrote {w.noted('digest')}"


# --- nothing of drome inside (BS-74)


@when('the text of every file under "{folder}" and of "{file}" is searched for {names}')
def search(context, folder, file, names):
    root = context.world.noted("root")
    under = root / folder.lstrip("/")
    files = [Path(path) for path, _ in walk(under)]
    assert files, f"the image holds no file under {folder}"
    found = []
    for path in [*files, root / file.lstrip("/")]:
        assert path.is_file(), f"the image's {path.relative_to(root)} is no file"
        body = path.read_bytes()
        found += [(str(path.relative_to(root)), n) for n in quoted(names) if n.encode() in body]
    context.world.note(found=found)


@when('a started server of it, whose container also holds "/run/drome/resources.json" listing a GPU, is called with '
      '"answer" on {n:d} cases of the tiny weights')
def answer_beside_drome(context, n):
    w = context.world
    folder = w.folder()
    (folder / "resources.json").write_text(
        json.dumps({**servers.NO_GPU, "gpus": [{"kind": "test-gpu"}]}), encoding="utf-8")
    server = w.started(mounts=[bind(folder, "/run/drome", True)], variant=the(context).variant)
    w.keep(server.client().run("answer", {"weights": server.give(data.packed()), "cases": server.give(data.cases(n))}))


@then("the search finds none of the three")
def search_finds_none(context):
    assert not context.world.noted("found"), f"these files name them: {context.world.noted('found')[:10]}"


@then('the config sets no environment variable whose name begins "{prefix}"')
def no_variable(context, prefix):
    found = [e for e in the(context).env() if e.startswith(prefix)]
    assert not found, f"the config sets {found}"


def answered_on(call, n, device):
    got = call.good().get("answers")
    assert isinstance(got, list) and len(got) == n, f"it did not complete with {n} answers: {call.said()}"
    on = call.meta().get("academia/device")
    assert isinstance(on, dict) and on.get("device") == device and on.get("gpuKind") is None, (
        f"its academia/device is {on!r}")


@then('the call completes with {n:d} answers, its "academia/device" giving the device "{device}"')
def completes_on(context, n, device):
    answered_on(context.world.last(), n, device)


# --- its commands (BS-64, BS-75 to BS-79)


@given("a container of the image given no GPU")
def container_no_gpu(context):
    context.world.note(variant=None, devices=[])
    image()


@given("a container of the CUDA image given no GPU")
def container_cuda(context):
    context.world.note(variant="cuda", devices=[])
    image("cuda")


@given("a container of the image given homelab's Arc")
def container_arc(context):
    context.world.note(variant=None, devices=servers.gpu())
    image()


@when('"academia {arguments}" is run in it')
def run_in_it(context, arguments):
    w = context.world
    if arguments.startswith("validate "):
        ran = run_validate(w, arguments.removeprefix("validate "))
    else:
        ran = run(["academia", *shlex.split(arguments)], devices=w.noted("devices"), variant=w.noted("variant"))
    w.note(ran=ran)


@when('"academia check --cases", "academia append" and "academia corpus" are each run in the container')
def run_gone(context):
    context.world.note(gone={name: run(["academia", name, *more]) for name, more in
                             (("check", ["--cases"]), ("append", []), ("corpus", []))})


@when('"academia --help" is run in the container')
def run_help(context):
    context.world.note(ran=run(["academia", "--help"]))


@when('the client lists the server\'s tools, and calls "{tool}" with {arguments}')
def list_and_call(context, tool, arguments):
    client = context.world.the_server().client()
    context.world.note(tools=client.tools())
    context.world.keep(client.call(tool, json.loads(arguments)))


@then("each of the three exits {status:d}, its standard error naming its command as an invalid choice")
def invalid_choices(context, status):
    for name, ran in context.world.noted("gone").items():
        assert ran.status == status and "usage:" in ran.err and re.search(
            rf"invalid choice: '?{name}\b", ran.err), ran.said()


@then("the help names the commands {names}, and no other")
def help_names(context, names):
    ran = context.world.noted("ran")
    # argparse lists its commands in braces, and each again on a line of its own.
    braces = re.search(r"\{([\w,-]+)\}", ran.out)
    assert ran.status == 0 and braces, f"the help lists no commands: {ran.said()}"
    assert sorted(braces.group(1).split(",")) == sorted(quoted(names)), f"the help lists {braces.group(0)}"


@then('the list holds no tool "{tool}"')
def list_holds_no(context, tool):
    assert tool not in context.world.noted("tools"), f"the server lists {tool}"


@then('the call is answered with the JSON-RPC error {code:d}, naming "{name}"')
def json_rpc_error(context, code, name):
    w = context.world
    call = w.last()
    error = call.first.error or {}
    message = str(error.get("message"))
    # FS-60: "and the tools it has"; `train` is not named by `pretrain`.
    missing = [n for n in [name, *w.noted("tools")] if not phrases.holds(message, n)]
    assert error.get("code") == code and not missing, f"it was answered {call.first.said()}; not named: {missing}"


@then("it exits {status:d}")
def it_exits(context, status):
    ran = context.world.noted("ran")
    assert ran.status == status, ran.said()


@then("it prints nothing to standard output")
def nothing_printed(context):
    ran = context.world.noted("ran")
    assert ran.out == "", ran.said()


@then('it writes to standard error a line beginning "{begins}" and saying "{text}"')
def writes_line(context, begins, text):
    ran = context.world.noted("ran")
    assert any(line.startswith(begins) and text in line for line in ran.err.splitlines()), ran.said()


def last_line(context):
    ran = context.world.noted("ran")
    try:
        got = json.loads((ran.out.strip().splitlines() or [""])[-1])
    except ValueError:
        got = None
    assert isinstance(got, dict), f"its last line is no JSON object: {ran.said()}"
    missing = [k for k in ("device", "name", "torch", "maxDifference", "facts") if k not in got]
    assert not missing, f"its last line holds no {', '.join(missing)}: {got}"
    return got


@then('its last line on standard output is a JSON object whose "device" is "{device}"')
def probe_device(context, device):
    assert last_line(context)["device"] == device, f"its last line is {last_line(context)}"


@then('its "maxDifference" is at most {most:g}')
def probe_difference(context, most):
    got = last_line(context)["maxDifference"]
    assert isinstance(got, (int, float)) and got <= most, f"its maxDifference is {got!r}"


@then('its "facts.driver" is a text')
def probe_driver(context):
    facts = last_line(context)["facts"]
    assert isinstance(facts, dict) and isinstance(facts.get("driver"), str), f"its facts are {facts!r}"


# --- academia serve and its device (BS-79)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@when('"academia serve {arguments}" is started in it')
def start_serve(context, arguments):
    w = context.world
    port, state = free_port(), w.folder()
    command = ["academia", "serve", *arguments.replace("<a free port>", str(port)).replace(
        "<a fresh folder>", "/state-root").split()]
    container = w.container(command, [bind(state, "/state-root")], net=True, variant=w.noted("variant"))
    w.note(served=container, port=port)


@then('it serves, its first line on standard error naming the device "{device}", and its "answer" on {n:d} cases of '
      'the tiny weights gives the device "{same}"')
def it_serves(context, device, n, same):
    container = context.world.noted("served")
    url = servers.ready(container)
    first = container.log().splitlines()[0]
    assert names_device(first, url, device), f"its first line is {first!r}"
    http = mcp.Http(url)
    args = {}
    for name, body in (("weights", data.packed()), ("cases", data.cases(n))):
        args[name] = mcp.name_of(body)
        status, answer, _ = http.request("PUT", f"{url}/artifacts/{args[name]['artifact'][7:]}", body,
                                         {"Content-Type": "application/octet-stream"})
        assert 200 <= status < 300, f"the PUT of the {name} was answered {status} {answer[:300]!r}"
    answered_on(mcp.Client(http).run("answer", args), n, same)


@then('it exits {status:d}, naming "{name}", and serves nothing')
def exits_and_serves_nothing(context, status, name):
    w = context.world
    container = w.noted("served")
    got = container.wait(REFUSED_WAIT)
    assert got == status and refuses(container.log(), name) and not servers.READY.search(container.log()), (
        f"it exited {got} and wrote {container.log()[-800:]!r}")
    with socket.socket() as s:
        s.settimeout(2)
        assert s.connect_ex(("127.0.0.1", w.noted("port"))) != 0, f"something serves at the port {w.noted('port')}"
