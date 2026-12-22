"""The GPU backend academia computes on, one for each image: its `ACADEMIA_BACKEND`, `xpu` unless set,
in academia:<version>, and `cuda` in academia:<version>-cuda. A GPU of any kind is used on device 0
of that backend; the kind is the owner's name for it. On a GPU, academia computes in bfloat16 where
the device has it natively and in float32 elsewhere; on the CPU, in float32."""
import os
import subprocess
import sys

BACKEND = os.environ.get("ACADEMIA_BACKEND", "xpu")
DEVICE = f"{BACKEND}:0"
BFLOAT16, FLOAT32 = "bfloat16", "float32"


def module(torch):
    """PyTorch's module of the backend, torch.xpu or torch.cuda, or None."""
    return getattr(torch, BACKEND, None)


def seen(torch):
    """Whether the backend sees a device."""
    b = module(torch)
    try:
        return b is not None and b.is_available() and b.device_count() > 0
    except Exception:  # noqa: BLE001 - a backend that cannot count its devices sees none
        return False


def found():
    """The device a server at an endpoint trains on when it is given none (FS-23): the first GPU
    the image's backend finds on the host, device 0, and `cpu` where it finds none, or where
    PyTorch cannot say. Asked in a process of its own, so that the server never holds PyTorch."""
    code = "import torch\nfrom academia import backend\nprint('seen' if backend.seen(torch) else 'none')"
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                           stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return "cpu"
    return DEVICE if r.returncode == 0 and r.stdout.strip().endswith("seen") else "cpu"


def unseen_reason(kind):
    """Why a call given a GPU the backend does not see ends `capability` (FS-22)."""
    return f"no {BACKEND} device sees the GPU given ({kind})"


def native_bf16(torch):
    """Whether device 0 of the backend computes bfloat16 natively: always on Intel's XPU, and on
    CUDA where it says so without emulation (the GTX 1650, Turing, does not)."""
    if BACKEND == "cuda":
        try:
            return bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:   # a PyTorch without the keyword
            return bool(torch.cuda.is_bf16_supported())
    return True


def precision(dev, torch=None):
    """`bfloat16` or `float32`: on a GPU, as it has native bfloat16; on the CPU, float32."""
    if dev == "cpu":
        return FLOAT32
    return BFLOAT16 if native_bf16(torch) else FLOAT32


def free(torch, dev):
    """The backend's cache returned to the device after a step, the step's tensors dropped: 1 on a
    GPU, counted as `cacheFreed`, and 0 on the CPU, which has none (FS-33)."""
    if dev == "cpu":
        return 0
    b = module(torch)
    if b is not None:
        b.empty_cache()
    return 1


def dtype(torch, name):
    return torch.bfloat16 if name == BFLOAT16 else torch.float32


def facts(torch):
    """What the backend knows of device 0, which the probe reports (FS-61): for cuda, the driver's
    version from NVML and the device's compute capability; for xpu, the driver's version."""
    if BACKEND == "cuda":
        major, minor = torch.cuda.get_device_capability(0)
        return {"driver": nvml_driver(), "capability": f"{major}.{minor}"}
    try:
        return {"driver": str(torch.xpu.get_device_properties(0).driver_version)}
    except Exception:  # noqa: BLE001 - a fact only reported
        return {"driver": None}


def nvml_driver():
    """NVML's nvmlSystemGetDriverVersion, from the host's libnvidia-ml.so.1, or None."""
    import ctypes
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError:
        return None
    try:
        if nvml.nvmlInit_v2() != 0:
            return None
        buf = ctypes.create_string_buffer(96)
        ok = nvml.nvmlSystemGetDriverVersion(buf, ctypes.c_uint(len(buf))) == 0
        return buf.value.decode("ascii", "replace") if ok and buf.value else None
    except (AttributeError, OSError):
        return None
    finally:
        try:
            nvml.nvmlShutdown()
        except (AttributeError, OSError):
            pass
