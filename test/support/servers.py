"""The two servers of FUNCTIONAL-SPECS.md's terms, each in a container of the image.

- **A server** (`Endpoint`) is `academia serve --http 127.0.0.1:0 --state <s> --files <f>` on the
  host's network, its port read from the line it writes once it answers.
- **Its folders** (`Folders`) are in one folder, bound whole as `/academia-test`. They are so on one
  mount, where a hard link can be made from one to another, as on a host where both are on one
  filesystem: over two mounts the system refuses it, and no scenario could see one (BS-87). What
  lies beside `<f>` is so on the server's side too, and outside `<f>` (BS-9). Its `/etc/hostname`
  is a file of the test's own, for the same reason. Servers that share folders are given the
  same `Folders`, and those that share a temporary directory the same one as `/tmp`.
- **A started server** (`Started`) is `academia serve` on its standard input and output, with
  `/artifacts`, `/out` and `/state` mounted, and `/run/tool/resources.json` unless it is given
  none. Where no scenario says what the file holds, it lists no GPU, and 4 processors.
- **A GPU** for the scenarios tagged @gpu is `ACADEMIA_TEST_GPU`, its device files joined by
  commas, such as `/dev/dri/renderD128`. Without it they fail saying so.
"""
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

from support import mcp
from support.cleanup import all_of, quietly
from support.containers import Container, bind, discard, own, tmpfs
from support.images import Missing

READY = re.compile(r"^academia serve: MCP at (http://[^\s,/]+:(\d+)/mcp)", re.M)
START_WAIT = 300     # the first start may read an image's files for the first time
SERVED = "/academia-test"
# A shell as the container's first process. It starts academia and outlives it, until SIGTERM.
OUTLIVES = "trap 'exit 0' TERM; academia \"$@\" & while :; do sleep 1 & wait $!; done"
NO_GPU = {"cpus": 4, "gpus": []}


def gpu():
    """The device files of the GPU the host gives the test."""
    given = [d for d in os.environ.get("ACADEMIA_TEST_GPU", "").split(",") if d]
    if not given:
        raise Missing("this scenario needs a GPU: ACADEMIA_TEST_GPU names no device file of one")
    gone = [d for d in given if not Path(d).exists()]
    if gone:
        raise Missing(f"ACADEMIA_TEST_GPU names {', '.join(gone)}, which this host does not have")
    return given


def folder(parent, name):
    path = parent / name
    path.mkdir()
    path.chmod(0o777)
    return path


class Folders:
    """A server's `--state`, `--files` and, where it is given one, `ACADEMIA_WORK`, under `base`."""

    def __init__(self, base):
        self.top = folder(base, "served")
        self.state = folder(self.top, "state")
        self.parent = folder(self.top, "files")
        self.files = folder(self.parent, "folder")
        self.work = folder(self.top, "work")

    def inside(self, path):
        """The path, in a server's container, of what is at `path` here."""
        return f"{SERVED}/{path.relative_to(self.top).as_posix()}"


class Server:
    """What both servers share: the container, its folders, and its clients."""

    def __init__(self, variant=None):
        self.variant = variant
        self.scratch = Path(tempfile.mkdtemp(prefix="academia-test-server-"))
        self.scratch.chmod(0o755)
        self.container = None
        self.clients = {}

    def client(self, revision=mcp.MODERN, tasks=True):
        key = revision, tasks and revision == mcp.MODERN
        if key not in self.clients:
            self.clients[key] = mcp.Client(self.transport(), revision, tasks)
        return self.clients[key]

    def log(self):
        return self.container.log() if self.container else ""

    def give(self, data):
        """`data` put where a call can name it: one artifact, or a list of them."""
        if isinstance(data, (list, tuple)):
            return [self.give(d) for d in data]
        named = mcp.name_of(data)
        self.put(named["artifact"][7:], data)
        return named

    def fetch(self, named, what="the result"):
        return mcp.checked(named, self.get(mcp.hex_of(named, what)), "the artifact")

    def close(self):
        container, self.container = self.container, None
        if container:
            all_of(container.stop,
                   lambda: discard([container.folder, self.scratch], variant=self.variant))
        else:
            shutil.rmtree(self.scratch, ignore_errors=True)


class Endpoint(Server):
    """`folders` are those it shares, its own where none are given; `work` gives it their `work` as
    its ACADEMIA_WORK. `state` False starts it with no `--state`, and a number makes its `--state` a
    filesystem of so many MiB, in its container alone. `tmp` is its `/tmp`. `outlived` starts it
    under a shell, which is its container's first process and outlives it."""

    def __init__(self, device=None, files=True, cpus=None, devices=(), folders=None, work=False, state=True,
                 tmp=None, mounts=(), outlived=False):
        super().__init__()
        try:
            self.folders = folders or Folders(self.scratch)
            self.state, self.parent, self.files = self.folders.state, self.folders.parent, self.folders.files
            self.work = self.folders.work
            self.hostname = self.scratch / "hostname"
            self.hostname.write_text("academia-test\n", encoding="utf-8")
            self.hostname.chmod(0o644)
            # Not read-only: a read through a read-only mount does not move its time of last access.
            given = [bind(self.folders.top, SERVED), bind(self.hostname, "/etc/hostname")]
            command = ["academia", "serve", "--http", "127.0.0.1:0"]
            if state is not False:
                command += ["--state", self.folders.inside(self.state)]
            if state is not True and state is not False:
                given.append(tmpfs(self.folders.inside(self.state), state))
            if tmp:
                given.append(bind(tmp, "/tmp"))
            if files:
                command += ["--files", self.folders.inside(self.files)]
            if device:
                command += ["--device", device]
            if outlived:
                command = ["/bin/sh", "-c", OUTLIVES, "sh", *command[1:]]
            env = [f"ACADEMIA_WORK={self.folders.inside(self.work)}"] if work else []
            self.container = Container(command, [*given, *mounts], env=env, net=True, cpus=cpus, devices=devices)
            self.url = ready(self.container)
            self.http = mcp.Http(self.url)
        except OSError as e:
            quietly(self.close)
            raise Missing(f"a server's folders could not be made: {e}") from None
        except AssertionError:
            quietly(self.close)
            raise

    def transport(self):
        return self.http

    def route(self, digest):
        return f"{self.url}/artifacts/{digest}"

    def has(self, data):
        """Whether the server holds the artifact `data`."""
        status, body, _ = self.http.request("HEAD", self.route(mcp.digest_of(data)[7:]))
        if status not in (200, 404):
            raise mcp.Refused(f"HEAD of an artifact was answered {status} {body[:300]!r}")
        return status == 200

    def put(self, digest, data):
        status, body, _ = self.http.request("PUT", self.route(digest), data,
                                            {"Content-Type": "application/octet-stream"})
        if not 200 <= status < 300:
            raise mcp.Refused(f"PUT of an artifact of {len(data)} bytes was answered {status} {body[:300]!r}")

    def get(self, digest):
        status, body, _ = self.http.request("GET", self.route(digest))
        if status != 200:
            raise mcp.Refused(f"GET of the artifact {digest} was answered {status} {body[:300]!r}")
        return body

    def place(self, name, data):
        """`data` as the file `name` of the server's folder: the argument that names it."""
        path = self.files / name
        path.write_bytes(data)
        path.chmod(0o644)
        return {"path": name}


def ready(container, wait=START_WAIT):
    """The address a server writes once it answers requests; fails when it writes none."""
    deadline = time.monotonic() + wait
    while True:
        alive = container.alive()
        got = READY.search(container.log())
        if got and int(got.group(2)) > 0:
            return got.group(1)
        if not alive:
            raise Missing(f"`{' '.join(container.command)}` ended with the status {container.wait(5)} and did not "
                          f"serve: it wrote {container.log()[-1000:]!r}")
        if time.monotonic() > deadline:
            raise Missing(f"`{' '.join(container.command)}` wrote no line `academia serve: MCP at "
                          f"http://<host>:<port>/mcp` with the port in use within {wait} s: it wrote "
                          f"{container.log()[-1000:]!r}")
        time.sleep(0.2)


class Started(Server):
    """`state` is an earlier started server's, to go on from: its `/state` is copied. `kept`, a
    Folders, gives it that state and that work as its `/state` and `/work` themselves."""

    def __init__(self, resources=NO_GPU, memory=None, mounts=(), env=(), devices=(), variant=None, state=None,
                 swap=True, kept=None):
        super().__init__(variant)
        self.options = {"resources": resources, "memory": memory, "mounts": list(mounts), "env": list(env),
                        "devices": list(devices), "variant": variant, "swap": swap}
        try:
            self.artifacts = folder(self.scratch, "artifacts")
            self.out = folder(self.scratch, "out")
            self.state = kept.state if kept else folder(self.scratch, "state")
            if state is not None:
                shutil.copytree(state, self.state, dirs_exist_ok=True)
            given = [bind(self.artifacts, "/artifacts", True), bind(self.out, "/out"), bind(self.state, "/state")]
            if kept:
                self.work = kept.work
                given.append(bind(kept.work, "/work"))
            if resources is not None:
                tool = folder(self.scratch, "tool")
                (tool / "resources.json").write_text(json.dumps(resources), encoding="utf-8")
                (tool / "resources.json").chmod(0o644)
                given.append(bind(tool, "/run/tool", True))
            self.container = Container(["academia", "serve"], [*given, *mounts], env=env, memory=memory,
                                       devices=devices, piped=True, variant=variant, swap=swap)
            self.stdio = mcp.Stdio(self.container.proc.stdin, self.container.proc.stdout, self.container.log)
            # It answers before anything else is asked of it, and before its input may be closed.
            self.client().ask("server/discover", timeout=START_WAIT)
        except OSError as e:
            quietly(self.close)
            raise Missing(f"a started server's folders could not be made: {e}") from None
        except AssertionError:
            quietly(self.close)
            raise

    def transport(self):
        return self.stdio

    def put(self, digest, data):
        path = self.artifacts / digest
        path.write_bytes(data)
        path.chmod(0o644)

    def get(self, digest):
        own([self.out], variant=self.variant)
        try:
            return (self.out / digest).read_bytes()
        except OSError as e:
            raise mcp.Refused(f"the file /out/{digest} cannot be read: {e}") from None

    def again(self):
        """A started server as this one was, with this one's `/state`; this one is ended."""
        self.container.stop()
        own([self.state], variant=self.variant)
        return Started(**self.options, state=self.state)


def holds(path, variant=None):
    """The files under a folder a server writes in, by their paths in it."""
    own([path], variant=variant)
    return sorted(p.relative_to(path).as_posix() for p in path.rglob("*") if not p.is_dir())
