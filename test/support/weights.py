"""A weights artifact, read with the standard library alone (FUNCTIONAL-SPECS.md, part 2): its tar,
its academia.json, the header of its GGUF and the header of its safetensors.

GGUF, versions 2 and 3, little-endian: `GGUF`, the version (u32), how many tensors and how many
metadata entries (u64 each), each entry (a string key, its type as u32, its value), then each
tensor's name, dimensions (a u32, and a u64 each), type (u32) and offset (u64). A string is its
length (u64) and its bytes; an array its items' type (u32), its length (u64) and its items.
"""
import io
import json
import random
import re
import struct
import tarfile

SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9


class Bad(AssertionError):
    """What academia made is not what it should be."""


def members(data, what="the weights artifact"):
    """{name: bytes} of a tar's files, without a leading `./`."""
    out = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            for m in tar:
                if m.isfile():
                    out[m.name.removeprefix("./")] = tar.extractfile(m).read()
    except tarfile.TarError as e:
        raise Bad(f"{what} is not a tar: {e}") from None
    return out


def changed(data, drop=(), add=None):
    """The tar `data` without its files `drop`, and with the files `add`, {name: bytes}, at its end."""
    out = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(data)) as old, \
            tarfile.open(fileobj=out, mode="w", format=tarfile.PAX_FORMAT) as new:
        for m in old:
            if m.name.removeprefix("./") not in drop:
                new.addfile(m, old.extractfile(m) if m.isfile() else None)
        for name, body in (add or {}).items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(body), 0o644
            new.addfile(info, io.BytesIO(body))
    return out.getvalue()


def replaced(data, change):
    """The tar `data` with `change(name, body)` as the body of each of its files, in its place; None
    leaves the file out."""
    out = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(data)) as old, \
            tarfile.open(fileobj=out, mode="w", format=tarfile.PAX_FORMAT) as new:
        for m in old:
            if not m.isfile():
                new.addfile(m)
                continue
            body = change(m.name.removeprefix("./"), old.extractfile(m).read())
            if body is not None:
                m.size = len(body)
                new.addfile(m, io.BytesIO(body))
    return out.getvalue()


TEMPLATE = b"tokenizer.chat_template"


def gguf_template(data, template=None):
    """The GGUF `data` with its chat template taken out, or with `template` in its place. No byte
    moves: the entry is given another name, or the template is filled up with spaces."""
    key = struct.pack("<Q", len(TEMPLATE)) + TEMPLATE
    at = data.find(key)
    if at < 0:
        return data
    if data.count(key) != 1:
        raise Bad("the GGUF holds its chat template more than once")
    if template is None:
        return data[:at + 8] + b"x" * len(TEMPLATE) + data[at + len(key):]
    kind, size = struct.unpack_from("<IQ", data, at + len(key))
    if kind != STRING or size < len(template.encode()):
        raise Bad(f"the GGUF's chat template is of type {kind} and {size} bytes: the test's does not fit")
    begin = at + len(key) + 12
    return data[:begin] + template.encode().ljust(size) + data[begin + size:]


def with_template(data, template=None):
    """The weights artifact `data` with its chat template taken out, or with `template` in its
    place, in its Hugging Face files and in its GGUF."""
    done = []

    def change(name, body):
        if name in ("hf/chat_template.jinja", "hf/chat_template.json"):
            return None
        if name == "hf/tokenizer_config.json":
            doc = json.loads(body)
            doc.pop("chat_template", None)
            if template is not None:
                doc["chat_template"] = template
            done.append(name)
            return json.dumps(doc, indent=2).encode()
        return gguf_template(body, template) if name == "model.gguf" else body

    out = replaced(data, change)
    if not done:
        raise Bad("the weights artifact holds no hf/tokenizer_config.json, where its chat template would be")
    return out


def unloadable(data):
    """The weights artifact `data`, its config.json given twice its hidden size, which its tensors
    have not."""
    def change(name, body):
        if name != "hf/config.json":
            return body
        doc = json.loads(body)
        doc["hidden_size"] *= 2
        return json.dumps(doc, indent=2).encode()

    out = replaced(data, change)
    files = members(out)
    size = document(files, "hf/config.json")["hidden_size"]
    held = tensors(part(files, "hf/model.safetensors"))["model.embed_tokens.weight"][1]
    if size != 2 * held:
        raise Bad(f"its hidden_size is {size}, and its tensors' {held}: it might be loaded")
    return out


def without_sequences(checkpoint, want):
    """The checkpoint, a tar, with `sequences` taken out of its run.json, which gave it as `want`."""
    doc = document(members(checkpoint, "the checkpoint"), "run.json")
    got = doc.pop("sequences", None)
    if got != want or isinstance(got, bool):
        raise Bad(f"the checkpoint's run.json gives sequences as {got!r}, not {want}: it gives {sorted(doc)}")
    return replaced(checkpoint, lambda name, body: json.dumps(doc).encode() if name == "run.json" else body)


def part(files, name):
    if name not in files:
        raise Bad(f"the artifact's tar holds no {name}: it holds {sorted(files)}")
    return files[name]


def document(files, name="academia.json"):
    """A JSON object among the artifact's files."""
    raw = part(files, name)
    try:
        got = json.loads(raw)
    except ValueError:
        got = None
    if not isinstance(got, dict):
        raise Bad(f"the {name} of the weights artifact is no JSON object: {raw[:300]!r}")
    return got


# --- GGUF


class Reader:
    def __init__(self, data):
        self.data, self.at = data, 0

    def take(self, form):
        size = struct.calcsize(form)
        if self.at + size > len(self.data):
            raise Bad("the GGUF ends inside its header")
        (value,) = struct.unpack_from(form, self.data, self.at)
        self.at += size
        return value

    def string(self):
        size = self.take("<Q")
        if self.at + size > len(self.data):
            raise Bad("the GGUF ends inside a string of its header")
        self.at += size
        return self.data[self.at - size:self.at].decode("utf-8", "replace")

    def value(self, kind):
        if kind == STRING:
            return self.string()
        if kind == ARRAY:
            inner, size = self.take("<I"), self.take("<Q")
            return [self.value(inner) for _ in range(size)]
        if kind not in SCALAR:
            raise Bad(f"the GGUF holds a value of the type {kind}, which there is not")
        return self.take(SCALAR[kind])


class Gguf:
    def __init__(self, data):
        if data[:4] != b"GGUF":
            raise Bad(f"model.gguf begins with {data[:4]!r}, not GGUF")
        r = Reader(data)
        r.at = 4
        version = r.take("<I")
        if version not in (2, 3):
            raise Bad(f"model.gguf is of GGUF's version {version}, which the test does not read")
        tensors, entries = r.take("<Q"), r.take("<Q")
        self.meta = {}
        for _ in range(entries):
            key = r.string()
            self.meta[key] = r.value(r.take("<I"))
        self.tensors = []
        for _ in range(tensors):
            self.tensors.append(r.string())
            for _ in range(r.take("<I")):
                r.take("<Q")
            r.take("<I")
            r.take("<Q")

    def blocks(self):
        """Its block count."""
        got = self.meta.get(f"{self.meta.get('general.architecture')}.block_count")
        if not isinstance(got, int):
            raise Bad(f"model.gguf declares no block count: its metadata has {sorted(self.meta)[:30]}")
        return got

    def layers(self):
        """The layers it holds a tensor of."""
        return {int(m.group(1)) for m in (re.match(r"blk\.(\d+)\.", t) for t in self.tensors) if m}

    def layer_problems(self):
        blocks, layers = self.blocks(), self.layers()
        out = [f"it declares {blocks} layers and holds no tensor of layer {n}"
               for n in sorted(set(range(blocks)) - layers)]
        out += [f"it declares {blocks} layers and holds a tensor of layer {n}" for n in sorted(layers) if n >= blocks]
        return out


# --- safetensors


def tensors(data):
    """{name: shape} of a safetensors file."""
    try:
        (size,) = struct.unpack_from("<Q", data)
        header = json.loads(data[8:8 + size])
        return {name: entry["shape"] for name, entry in header.items() if name != "__metadata__"}
    except (struct.error, ValueError, KeyError, TypeError, AttributeError) as e:
        raise Bad(f"model.safetensors could not be read: {type(e).__name__}: {e}") from None


def parameters(shapes):
    total = 0
    for shape in shapes.values():
        n = 1
        for d in shape:
            n *= d
        total += n
    return total


def padding(size):
    """A safetensors file of one tensor of `size` bytes, which nothing compresses."""
    header = json.dumps({"padding": {"dtype": "U8", "shape": [size], "data_offsets": [0, size]}}).encode()
    header += b" " * (-len(header) % 8)
    return struct.pack("<Q", len(header)) + header + random.Random(1).randbytes(size)
