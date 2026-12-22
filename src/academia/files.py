"""Where academia works, and the weights artifact it reads and writes: a tar of `hf/`, the model's
Hugging Face files, `model.gguf` and `academia.json` (FUNCTIONAL-SPECS.md, part 2, "weights
artifact")."""
import errno
import io
import json
import lzma
import os
import tarfile
import tempfile
import traceback
import zlib
from pathlib import Path

from academia import __version__, temporary

# What reading a file that is no whole tar raises, compressed or not, besides an OSError.
BAD_TAR = (tarfile.TarError, EOFError, ValueError, RecursionError, zlib.error, lzma.LZMAError)
try:
    from compression.zstd import ZstdError      # Python 3.14's tarfile reads zstd too
    BAD_TAR += (ZstdError,)
except ImportError:
    pass
# The errors of the system that say a file is not there, or is no file, and not that it failed.
ABSENT = (errno.ENOENT, errno.ENOTDIR, errno.EISDIR)

# The Hugging Face files a weights artifact keeps under hf/, beside every *.safetensors.
HF_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "tokenizer.model", "vocab.json", "merges.txt",
            "chat_template.jinja", "chat_template.json", "added_tokens.json",
            "model.safetensors.index.json")
MANIFEST = "academia.json"
GGUF = "model.gguf"
# The scratch space of a container that is given one (FS-21).
WORK = "/work"


def scratch_bases():
    """The folders that scratch files may go to, the first where one can be made (FS-21):
    ACADEMIA_WORK when it is set, then /work, each where it is a writable directory; and the
    temporary directory only where neither is, whatever then fails in them. An unset ACADEMIA_WORK
    is skipped, not taken as the temporary directory."""
    bases = [os.environ["ACADEMIA_WORK"]] if os.environ.get("ACADEMIA_WORK") else []
    return [b for b in [*bases, WORK] if os.path.isdir(b) and os.access(b, os.W_OK)] or [tempfile.gettempdir()]


def hf_files(src):
    """The files of the Hugging Face model directory `src` a weights artifact keeps."""
    src = Path(src)
    out = [p for p in sorted(src.iterdir()) if p.is_file() and (p.name in HF_FILES or p.suffix == ".safetensors")]
    return out


def chat_template(src):
    """The chat template of the model directory `src`, and the file it is in; (None, the file
    looked in) when it has none."""
    src = Path(src)
    for name in ("chat_template.jinja",):
        p = src / name
        if p.is_file() and p.read_text(encoding="utf-8").strip():
            return p.read_text(encoding="utf-8"), p
    for name in ("chat_template.json", "tokenizer_config.json"):
        p = src / name
        if not p.is_file():
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        t = doc.get("chat_template")
        if isinstance(t, list):  # named templates: the default one
            t = next((x.get("template") for x in t if isinstance(x, dict) and x.get("name") == "default"), None)
        if isinstance(t, str) and t.strip():
            return t, p
    return None, src / "tokenizer_config.json"


def manifest(made, **fields):
    doc = {"academia": __version__, "made": made}
    doc.update(fields)
    return doc


def write_artifact(out, hf_dir, gguf, doc, look=None):
    """The weights artifact at `out`: `hf/` from `hf_dir`, `model.gguf` and `academia.json`. Written
    beside `out` and renamed into place once whole, so a failure leaves no tar, and nor does a
    cancel, which `look` raises: it is called at each write, also within one large file."""
    out = Path(out)
    with temporary.mine.file(out.parent, look) as new:
        with tarfile.open(fileobj=new, mode="w", format=tarfile.PAX_FORMAT) as t:
            for p in hf_files(hf_dir):
                t.add(str(p), arcname=f"hf/{p.name}", filter=_plain)
            t.add(str(gguf), arcname=GGUF, filter=_plain)
            data = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode()
            info = _plain(tarfile.TarInfo(MANIFEST))
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        new.becomes(out)
    return out


def _plain(info):
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = 0
    info.mode = 0o644 if info.isreg() else info.mode
    return info


def member_name(m):
    """A tar member's name, with no `./` before it."""
    return m.name[2:] if m.name.startswith("./") else m.name


class _Reading:
    """What is read of a tar while this is entered: a fault of its bytes is raised as ValueError, and
    an error of the system, such as that of a disk, as it is. Nothing is written within it, so
    that a full disk is never the artifact's fault. A decompressor's own OSError has no errno."""

    def __enter__(self):
        return self

    def __exit__(self, kind, e, _):
        if isinstance(e, BAD_TAR) or (isinstance(e, OSError) and e.errno is None):
            raise ValueError(f"it is not a weights artifact: {e or kind.__name__}") from None


class _Looked(io.FileIO):
    """A file open to be read, with `look` called before each read: also as a compressed tar's
    members are passed over, for which they are read, and nothing of them is written."""

    def __init__(self, path, look):
        super().__init__(path, "rb")
        self.look = look

    def readinto(self, buffer):
        self.look()
        return super().readinto(buffer)


def read_artifact(path, dest, tensors=True, look=None):
    """A weights artifact's `hf/` unpacked under `dest`/hf, without its *.safetensors unless
    `tensors`, and its academia.json: (hf dir, manifest, path of model.gguf or None). Raises
    ValueError when it is not one; an error in writing it is raised as it is. So is what `look`
    raises, as where the call was cancelled: it is called at each read and each write, also within
    one large file, and what was unpacked by then is in the call's scratch folder, and goes with it."""
    look = look or (lambda: None)
    with io.BufferedReader(_Looked(path, look)) as f:
        return _read_artifact(f, Path(dest), tensors, look)


def _read_artifact(f, dest, tensors, look):
    hf = dest / "hf"
    hf.mkdir(parents=True, exist_ok=True)
    doc, gguf, reading = None, None, _Reading()
    with reading:
        t = tarfile.open(fileobj=f)
    try:
        while True:
            with reading:
                m = t.next()
            if m is None:
                break
            name = member_name(m)
            if not m.isfile():
                continue
            if name == MANIFEST:
                with reading:
                    doc = json.load(t.extractfile(m))
            elif name == GGUF:
                gguf = dest / GGUF
                _unpack(t, m, gguf, reading, look)
            elif name.startswith("hf/") and "/" not in name[3:] and name[3:] not in ("", ".", ".."):
                if tensors or not name.endswith(".safetensors"):
                    _unpack(t, m, hf / name[3:], reading, look)
    finally:
        t.close()
    if not isinstance(doc, dict) or not (hf / "config.json").is_file():
        raise ValueError("it is not a weights artifact: it holds no academia.json or no hf/config.json")
    return hf, doc, gguf


def _unpack(t, m, dest, reading, look):
    """The member `m` of the tar `t` written to `dest`."""
    with reading:
        src = t.extractfile(m)
    try:
        out = open(dest, "wb")
    except ValueError as e:     # a name no file can have
        raise ValueError(f"it is not a weights artifact: the name {m.name!r}: {e}") from None
    except OSError as e:
        if e.errno != errno.ENAMETOOLONG:
            raise
        raise ValueError(f"it is not a weights artifact: the name {m.name[:80]!r}... is too long") from None
    with src, out:
        while True:
            with reading:
                chunk = src.read(1 << 20)
            if not chunk:
                return
            look()
            out.write(chunk)


def fault_of_data(e):
    """Whether `e`, raised as a library read a model's files, is a fault of those files: one that is
    missing or cannot be parsed. Too little memory, a package that cannot be imported and a disk
    that fails are not."""
    if isinstance(e, OSError):
        return e.errno is None or e.errno in ABSENT
    return isinstance(e, Exception) and not isinstance(e, (MemoryError, ImportError))


def _json_object(path):
    """The JSON object of the file; ValueError where it holds none."""
    try:
        doc = json.loads(path.read_bytes().decode("utf-8"))
    except (ValueError, RecursionError) as e:
        raise ValueError(f"hf/{path.name} is not JSON: {e}") from None
    if not isinstance(doc, dict):
        raise ValueError(f"hf/{path.name} is not a JSON object")
    return doc


# The longest header the safetensors library reads.
TENSORS_HEADER = 100_000_000


def _tensors_problem(path):
    """Why the file is no whole safetensors file, or None: its header is read, and no tensor."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if size < 8 or n > size - 8:
            return "its header is cut short"
        if n > TENSORS_HEADER:
            return f"its header is {n} bytes, above {TENSORS_HEADER}"
        try:
            header = json.loads(f.read(n))
            ends = [t["data_offsets"][1] for name, t in header.items() if name != "__metadata__"]
            end = max(ends, default=0)
            if 8 + n + end != size:
                return f"its tensors are {end} bytes, and it holds {size - 8 - n}"
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError) as e:
            return f"its header cannot be read: {type(e).__name__}: {e}"
    return None


def model_problem(hf):
    """Why the model of the weights artifact unpacked at `hf` cannot be loaded, or None: its
    config.json, and the safetensors files Transformers loads, model.safetensors or else those its
    index names, are there and whole. A file it does not load is not read."""
    hf = Path(hf)
    try:
        _json_object(hf / "config.json")
        index = hf / "model.safetensors.index.json"
        names = ["model.safetensors"]
        if not (hf / names[0]).is_file() and index.is_file():
            named = _json_object(index).get("weight_map")
            if not isinstance(named, dict) or not named or not all(isinstance(v, str) for v in named.values()):
                return f"hf/{index.name} names no file"
            names = sorted(set(named.values()))
    except ValueError as e:
        return str(e)
    for name in names:
        p = hf / name
        if Path(name).name != name or not p.is_file():
            return f"it holds no hf/{name}"
        why = _tensors_problem(p)
        if why:
            return f"hf/{name} is not a whole safetensors file: {why}"
    return None


def tokenizer_of(hf):
    """The model's tokenizer, from its Hugging Face files. Raises ValueError where those files are
    at fault, and anything else as it is."""
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(str(hf), local_files_only=True)
    except Exception as e:  # noqa: BLE001 - what is no fault of the files is raised again
        if not fault_of_data(e):
            raise
        raise ValueError(f"its tokenizer cannot be loaded: {type(e).__name__}: {e}") from e


def rendered(e):
    """Whether `e` was raised as a template was rendered, and not as it was compiled."""
    from jinja2 import Template
    rendering = (Template.render.__code__, Template.generate.__code__)
    return any(frame.f_code in rendering for frame, _ in traceback.walk_tb(e.__traceback__))


def check_template(tokenizer):
    """Raises ValueError, saying why, where the tokenizer has no chat template, or one that is no
    template, such as one that does not parse (FS-17, FS-43): the weights' fault, whatever is laid
    out with it. Transformers compiles a template as it first lays something out, so a message is
    laid out here that is no one's. Jinja makes a template Python's code, and what that cannot be,
    such as a `break` outside a loop, is told by Python, and not as Jinja's own error. That a
    template refuses the message as it is rendered is no fault, whatever it raises: it may take
    only others, and what it cannot lay out is complained of then."""
    from jinja2 import TemplateSyntaxError
    try:
        template = tokenizer.get_chat_template()
    except ValueError as e:
        raise ValueError(f"it has no chat template: {e}") from e
    if not isinstance(template, str):
        raise ValueError(f"its chat template is no template: it is no text, but a {type(template).__name__}")
    if not template.strip():
        raise ValueError("it has no chat template: the one it gives is empty")
    try:
        tokenizer.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True,
                                      enable_thinking=False)
    except Exception as e:  # noqa: BLE001 - what is no fault of the files is raised again
        # Jinja's error is of a compile alone. Python's, and one nested too deep to compile, may
        # be of either.
        if isinstance(e, TemplateSyntaxError) or isinstance(e, (SyntaxError, RecursionError)) and not rendered(e):
            raise ValueError(f"its chat template is no template: {type(e).__name__}: {e}") from e
        if not fault_of_data(e):
            raise


def mismatched(info):
    """Why a model cannot be loaded whose tensors have other shapes than its config.json gives, as
    Transformers' loading information `info` names them, or None."""
    found = sorted(str(k[0] if isinstance(k, (list, tuple)) else k) for k in info["mismatched_keys"])
    if not found:
        return None
    return (f"{len(found)} of its tensors have other shapes than its config.json gives them, such as {found[0]}")
