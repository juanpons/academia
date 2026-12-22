"""A Hugging Face model converted to GGUF with llama.cpp's own converter and quantizer, as academia's
image holds them, and read back: the file declares the layers it holds and no other (FS-38,
FS-39)."""
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

from academia import cgroup, ending, files, temporary

LLAMA = Path(os.environ.get("ACADEMIA_LLAMA_CPP", "/opt/llama.cpp"))
# What the converter writes itself; any other type is written f16 first, then quantized.
DIRECT = {"f32", "f16", "bf16", "q8_0"}
DEFAULT = "q8_0"
# The types llama-quantize writes, by their names (llama.cpp v0.8.0, tools/quantize/quantize.cpp).
QUANTIZED = set("""
    q1_0 q2_0 q4_0 q4_1 mxfp4_moe q5_0 q5_1 iq2_xxs iq2_xs iq2_s iq2_m iq1_s iq1_m tq1_0 tq2_0 q2_k q2_k_s
    iq3_xxs iq3_s iq3_m q3_k iq3_xs q3_k_s q3_k_m q3_k_l iq4_nl iq4_xs q4_k q4_k_s q4_k_m q5_k q5_k_s q5_k_m
    q6_k q8_0 f16 bf16 f32 copy""".split())
# The keys under `<architecture>.` that hold, for a model of any architecture, one value or an array
# of one for each layer: llama.cpp refuses a file whose array of them has another length than its
# block count (v0.8.0, src/llama-model.cpp and get_key_or_arr). An array of another key may be one
# for each layer too, in some architectures, and nothing in the file says so.
PER_LAYER = ("attention.head_count", "attention.head_count_kv", "expert_used_count", "feed_forward_length")
LAYER = re.compile(r"^blk\.(\d+)\.")
# Where a configuration declares its next-token prediction layers: Qwen3.5's key, at the top or
# under text_config.
MTP_KEYS = ("mtp_num_hidden_layers",)
# The names of a saved model's next-token prediction tensors, as llama.cpp's converter reads them.
MTP_TENSOR = re.compile(r"^(model\.)?mtp\.")


def type_problem(gguf_type):
    """Why a GGUF cannot be written in the type, or None."""
    if isinstance(gguf_type, str) and gguf_type.lower() in DIRECT | QUANTIZED:
        return None
    return f"gguf_type {gguf_type}: it is none llama.cpp writes, such as {DEFAULT}, f16 or q4_k_m"


class Ended(RuntimeError):
    """The process `what` ended with the status `code` and no whole GGUF; `kills` is
    cgroup.oom_kills() just before it was started (FS-68)."""

    def __init__(self, what, code, kills, said):
        super().__init__(f"{what} ended with the status {code}: {said}")
        self.what, self.code, self.kills = what, code, kills


def run_alone(command, env=None, keep=None):
    """`command` run to its end, holding what `keep` does: (its exit status, what it wrote to its
    standard output, and to its standard error)."""
    with temporary.start(command, keep, env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        try:
            said, err = proc.communicate()
        except BaseException:
            proc.kill()
            raise
    return proc.returncode, said, err


def convert(hf, out, gguf_type=DEFAULT, test_extra_layer=False, run=None, test_end=None):
    """`hf`, a Hugging Face model directory, as the GGUF file `out` of type `gguf_type`, read back
    once written: (out, its block count). Raises Ended where the converter or the quantizer ends
    with an error, and RuntimeError when the file cannot be written otherwise or read back, or
    when it declares a layer it does not hold (FS-39). `test_end` may end either (academia.ending).
    `run` runs the two, as `run_alone` does when it is not given: a tool's call gives one that a
    cancelled task stops."""
    run = run or run_alone
    gguf_type = gguf_type.lower()
    out = Path(out)
    flags = no_mtp_flags(hf)
    if gguf_type in DIRECT:
        _convert(hf, out, gguf_type, flags, run, test_end)
    else:
        f16 = out.with_name(out.name + ".f16")
        try:
            _convert(hf, f16, "f16", flags, run, test_end)
            quantize = shutil.which("llama-quantize")
            if not quantize:
                raise RuntimeError("there is no llama-quantize in the image")
            command = [quantize, str(f16), str(out), gguf_type.upper()]
            if ending.asked(test_end, "quantizer"):
                command = [sys.executable, "-m", "academia.ending", test_end]
            kills = cgroup.oom_kills()
            code, said, err = run(command)
            if code != 0:
                raise Ended("the quantizer", code, kills, f"llama-quantize to {gguf_type}: {(err or said)[-1500:]}")
        finally:
            if f16.exists():
                f16.unlink()
    try:
        if test_extra_layer:
            raise_block_count(out, layout(out)["blocks"] + 1)
        return out, check(out)
    except Exception as e:  # noqa: BLE001 - what is no fault of the file is raised as it is
        out.unlink(missing_ok=True)
        if isinstance(e, RuntimeError) or not files.fault_of_data(e):
            raise
        raise RuntimeError(f"the GGUF cannot be read back: {type(e).__name__}: {e}") from e


def mtp_declared(hf):
    """The next-token prediction layers the model's config.json declares, 0 when none."""
    try:
        config = json.loads((Path(hf) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    for doc in (config, config.get("text_config") or {}):
        for key in MTP_KEYS:
            n = doc.get(key)
            if isinstance(n, int) and n > 0:
                return n
    return 0


def safetensors_names(path):
    """The tensor names of a safetensors file, from its header alone."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return [k for k in header if k != "__metadata__"]


def holds_mtp(hf):
    """Whether the saved model holds any next-token prediction tensor."""
    return any(MTP_TENSOR.match(name) for p in sorted(Path(hf).glob("*.safetensors"))
               for name in safetensors_names(p))


def no_mtp_flags(hf):
    """The converter's `--no-mtp` where the configuration declares next-token prediction layers
    the saved model does not hold: the converter then writes the block count of the main layers,
    no `nextn_predict_layers`, and per-layer arrays of that length (llama.cpp v0.8.0's
    `_QwenMtpMixin`). The model academia saves after training holds the main layers alone."""
    return ["--no-mtp"] if mtp_declared(hf) and not holds_mtp(hf) else []


def _convert(hf, out, outtype, flags=(), run=run_alone, test_end=None):
    kills = cgroup.oom_kills()
    code, said, err = run([sys.executable, "-m", "academia.convert", str(hf), "--outfile", str(out), "--outtype", outtype,
                           *flags], env={**os.environ, "NO_LOCAL_GGUF": "1", ending.ENV: test_end or ""})
    if code != 0 or not Path(out).is_file():
        raise Ended("the converter", code, kills, f"convert_hf_to_gguf.py: {(err or said)[-2000:]}")


def reader(path, mode="r"):
    """gguf-py's reader of `path`, the image's own (/opt/llama.cpp/gguf-py), as llama.cpp's tools read it."""
    sys.path.insert(0, str(LLAMA / "gguf-py"))
    from gguf import GGUFReader
    return GGUFReader(str(path), mode)


def layout(path):
    """What `path` declares and holds: its architecture, its block count, the layers its tensors
    belong to, and the length of each array among its PER_LAYER keys."""
    r = reader(path)
    arch = r.get_field("general.architecture").contents()
    field = r.get_field(f"{arch}.block_count")
    blocks = int(field.contents()) if field is not None else 0
    held = sorted({int(m.group(1)) for t in r.tensors if (m := LAYER.match(t.name))})
    arrays = {}
    for key in (f"{arch}.{k}" for k in PER_LAYER):
        f = r.get_field(key)
        if f is not None and f.types and f.types[0].name == "ARRAY":
            arrays[key] = len(f.data)
    return {"arch": arch, "blocks": blocks, "held": held, "arrays": arrays}


def check(path):
    """The block count of `path`, once every layer below it holds a tensor, none at or above it
    does, and every array among its PER_LAYER keys has its length. Otherwise RuntimeError, naming
    the first fault (FS-39)."""
    got = layout(path)
    b = got["blocks"]
    held = set(got["held"])
    missing = next((n for n in range(b) if n not in held), None)
    if missing is not None:
        raise RuntimeError(f"the GGUF declares {b} layers and holds no tensor of layer {missing}")
    beyond = next((n for n in sorted(held) if n >= b), None)
    if beyond is not None:
        raise RuntimeError(f"the GGUF declares {b} layers and holds a tensor of layer {beyond}")
    for key, k in sorted(got["arrays"].items()):
        if k != b:
            raise RuntimeError(f"the GGUF declares {b} layers and its {key} has {k} entries")
    return b


def raise_block_count(path, blocks):
    """The argument `test_gguf_extra_layer`: the file's block count set to `blocks`, in place."""
    r = reader(path, "r+")
    arch = r.get_field("general.architecture").contents()
    field = r.get_field(f"{arch}.block_count")
    field.parts[field.data[0]][0] = blocks
    r.data.flush()
