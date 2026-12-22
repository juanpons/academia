"""llama.cpp's convert_hf_to_gguf.py, run as it is, with one difference: a byte-level BPE tokenizer
whose pre-tokenizer it does not recognise by its hash is converted as GPT-2's, which is the
byte-level pre-tokenizer such a tokenizer declares. The converter knows a tokenizer by the token ids
it gives a fixed text, so a model with a vocabulary of its own, such as a small test model's, is
otherwise refused."""
import json
import logging
import os
import sys
from pathlib import Path

from academia import ending

LLAMA = Path(os.environ.get("ACADEMIA_LLAMA_CPP", "/opt/llama.cpp"))


def byte_level(hf):
    """Whether the tokenizer of `hf` pre-tokenizes at the byte level, as GPT-2's does."""
    try:
        doc = json.loads((Path(hf) / "tokenizer.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    pre = doc.get("pre_tokenizer") or {}
    steps = pre.get("pretokenizers") if pre.get("type") == "Sequence" else [pre]
    return any((s or {}).get("type") == "ByteLevel" for s in steps or [])


def main(argv):
    ending.here(os.environ.get(ending.ENV), "converter")
    sys.path.insert(0, str(LLAMA))
    sys.path.insert(0, str(LLAMA / "gguf-py"))
    import convert_hf_to_gguf as c

    hf = next((a for a in argv if not a.startswith("-")), None)
    # Where the converter keeps its model classes: its package `conversion` in llama.cpp v0.8.0,
    # the script itself in older releases.
    homes = [c]
    try:
        import conversion.base
        homes.insert(0, conversion.base)
    except ImportError:
        pass
    for home, name in ((h, n) for h in homes for n in ("TextModel", "Model")):
        cls = getattr(home, name, None)
        if cls is None or not hasattr(cls, "get_vocab_base_pre"):
            continue
        original = cls.get_vocab_base_pre

        def get_vocab_base_pre(self, tokenizer, _original=original):
            try:
                return _original(self, tokenizer)
            except NotImplementedError:
                if hf and byte_level(hf):
                    logging.warning("academia: the BPE pre-tokenizer is not one llama.cpp knows by its hash; "
                                    "it is byte-level, converted as gpt-2's")
                    return "gpt-2"
                raise

        cls.get_vocab_base_pre = get_vocab_base_pre
        break
    sys.argv = ["convert_hf_to_gguf.py", *argv]
    return c.main()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
