"""`academia probe` (FS-61), which academia's images name in their label `org.drome.gpu.probe` (FS-58):
it exits 0 when PyTorch sees device 0 of the image's backend (backend.py) and a seeded 256 x 256
float32 product on it matches the CPU's, and 1, saying why, otherwise. Its last line is then a
JSON object whose `facts` are what the backend knows of the device. It needs no server, no file
and no network."""
import json
import sys
import warnings

from academia import backend

SIZE = 256
SEED = 0
TOLERANCE = 1e-3


def fail(why):
    """One line, whatever lines the reason has."""
    print(f"academia probe: {' '.join(why.split())}", file=sys.stderr, flush=True)
    return 1


def probe():
    # A failure is told in one line, with no warning of Python's beside it.
    warnings.simplefilter("ignore")
    try:
        import torch
    except Exception as e:  # noqa: BLE001 - whatever stops PyTorch loading fails the probe
        return fail(f"PyTorch cannot be imported: {e}")
    b = backend.BACKEND
    if not backend.seen(torch):
        return fail(f"no {b} device")
    g = torch.Generator().manual_seed(SEED)
    a = torch.randn(SIZE, SIZE, generator=g, dtype=torch.float32)
    m = torch.randn(SIZE, SIZE, generator=g, dtype=torch.float32)
    on_cpu = a @ m
    try:
        on_gpu = (a.to(backend.DEVICE) @ m.to(backend.DEVICE)).to("cpu")
    except Exception as e:  # noqa: BLE001 - a device that cannot compute fails the probe
        return fail(f"the {b} device could not multiply: {e}")
    diff = float((on_cpu - on_gpu).abs().max())
    if not diff <= TOLERANCE:
        return fail(f"the {b}'s {SIZE} x {SIZE} product differs from the CPU's by up to {diff}, above {TOLERANCE}")
    try:
        name = backend.module(torch).get_device_name(0)
    except Exception:  # noqa: BLE001 - a name is only shown
        name = None
    try:
        facts = backend.facts(torch)
    except Exception:  # noqa: BLE001 - facts are only reported
        facts = None
    print(json.dumps({"device": backend.DEVICE, "name": name, "torch": torch.__version__, "maxDifference": diff,
                      "facts": facts}), flush=True)
    return 0
