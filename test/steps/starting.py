"""Servers, started servers and their folders (FUNCTIONAL-SPECS.md, "Terms"; support/servers.py).

- **A checkpoint kept in `/state`** is read from the folder bound there.
- **"Whose /tmp holds 64 MiB"** is a tmpfs of that size at `/tmp`, and the 1 GiB folder another,
  at `/work` or at `/room`. "With no /work" mounts nothing there: the image's own `/work`, where
  it has one, is on the container's read-only root, and no writable folder.
- **"On a host with no GPU of the image's backend"** is the container, which is given none.
- **"With no swap"** is read back from the container's own cgroup, with its memory limit: with
  swap, the kernel would swap what a process takes, and kill none (BS-89).
- **A GPU of a kind the host has not** is named in the resources file, with no device behind it.
"""
import json
import os
import re

from behave import given, then

from support import servers
from support.containers import tmpfs
from support.images import Missing, image

LINK = "link"


@given("a server")
def a_server(context):
    context.world.a_server()


@given('a server whose folder holds "link", a link to a folder outside it')
def a_server_with_a_link(context):
    server = context.world.a_server()
    # Relative, so that it leads to the same folder on the host and in the container. The folder
    # and its file are made by the step that calls the server with a path (files.py).
    os.symlink("../outside", server.files / LINK)


@given("a server started {how}")
def a_server_started(context, how):
    w = context.world
    if how == 'with no "--files"':
        w.endpoint(files=False)
    elif how == 'with no "--state", in a temporary directory that another will share, and serving':
        tmp = w.folder()
        tmp.chmod(0o1777)
        w.note(tmp=tmp)
        server = w.endpoint(state=False, tmp=tmp)
        server.client().ask("server/discover").ok()
    elif how == 'with "--device cpu"':
        w.endpoint(device="cpu")
    elif how == 'with no "--device", on a host with no GPU of the image\'s backend':
        w.endpoint()
    elif how == 'with no "--device", on a host with an Arc GPU it is given':
        w.endpoint(devices=servers.gpu())
    elif how == "with --device cpu in a container limited to processors 0 to 2":
        image()
        here = os.sched_getaffinity(0)
        if not {0, 1, 2} <= here:
            raise Missing(f"this host has no processors 0 to 2 to limit a container to: it has {sorted(here)}")
        w.endpoint(device="cpu", cpus="0-2")
    else:
        raise NotImplementedError(f"a server started {how}")


# --- started servers


def gpu_list(text):
    if text == "no GPU":
        return []
    if text == "two GPUs":
        return [{"kind": "test-gpu"}, {"kind": "test-gpu"}]
    return [{"kind": re.fullmatch(r'one GPU of the kind "([^"]+)"', text).group(1)}]


def listing(text):
    return {**servers.NO_GPU, "gpus": gpu_list(text)}


@given('a started server with an empty "/state"')
def started_with_state(context):
    context.world.started()


@given('a started server limited to {n:d} GiB of memory, with an empty "/state"')
def started_limited_with_state(context, n):
    context.world.started(memory=n * 1024)


@given("a started server given no GPU and limited to {n:d} GiB of memory, with no swap")
def started_without_swap(context, n):
    container = context.world.started(memory=n * 1024, swap=False).container
    got = container.cgroup("memory.max"), container.cgroup("memory.swap.max")
    assert got == (str(n << 30), "0"), f"the container's limits of memory and of swap are {got}"


@given("a started server limited to {n:d} MiB of memory")
def started_limited(context, n):
    context.world.started(memory=n)


@given('a started server whose "/tmp" holds {n:d} MiB, {room}')
def started_with_room(context, n, room):
    if room == 'with a writable "/work" of 1 GiB':
        context.world.started(mounts=[tmpfs("/tmp", n), tmpfs("/work", 1024)])
    elif room == 'with no "/work", and "ACADEMIA_WORK" naming a writable folder of 1 GiB':
        context.world.started(mounts=[tmpfs("/tmp", n), tmpfs("/room", 1024)], env=["ACADEMIA_WORK=/room"])
    else:
        raise NotImplementedError(room)


@given('a started server whose "/run/tool/resources.json" lists {gpus}')
def started_listing(context, gpus):
    context.world.started(resources=listing(gpus))


@given('a started server given the host\'s Arc GPU, listed in its "/run/tool/resources.json"')
def started_with_arc(context):
    context.world.started(resources=listing('one GPU of the kind "arc"'), devices=servers.gpu())


@given("a started server with no resources file")
def started_without_resources(context):
    context.world.started(resources=None)


@given("a started server whose resources file is {doc}")
def started_with_resources(context, doc):
    context.world.started(resources=json.loads(doc))


@given('a started server of the image on homelab, its resources file listing one GPU of the kind "{kind}"')
def started_on_homelab(context, kind):
    context.world.started(resources=listing(f'one GPU of the kind "{kind}"'), devices=servers.gpu())


@given('a started server of the image, its resources file listing one GPU of the kind "{kind}", with no device '
       'behind it')
def started_with_no_device(context, kind):
    context.world.started(resources=listing(f'one GPU of the kind "{kind}"'))


@given('a started server of the CUDA image, its resources file listing one GPU of the kind "{kind}"')
def started_cuda(context, kind):
    context.world.started(resources=listing(f'one GPU of the kind "{kind}"'), variant="cuda")


# --- their folders


def folder(context, path):
    server = context.world.the_server()
    assert isinstance(server, servers.Started), f"the scenario's server is no started server, with a {path}"
    return servers.holds(getattr(server, path.lstrip("/")), server.variant)


@then('"{path}" is empty')
def is_empty(context, path):
    found = folder(context, path)
    assert not found, f"{path} holds {found[:10]}"


@then('"{path}" holds a file')
def holds_a_file(context, path):
    assert folder(context, path), f"{path} holds no file"


@then('nothing is written under "{path}"')
def nothing_written(context, path):
    is_empty(context, path)
