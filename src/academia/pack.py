"""`academia pack <hf-dir> <out.tar>`: a weights artifact made from a Hugging Face model's files
(FS-14), refused for a model with no chat template (FS-15)."""
import sys
from pathlib import Path

from academia import files, gguf, temporary


def pack(src, out, gguf_type=gguf.DEFAULT):
    """Exit status: 0 with the tar at `out`; 1, writing nothing, when `src` cannot be packed."""
    src, out = Path(src), Path(out)
    if not (src / "config.json").is_file():
        print(f"academia pack: {src} is not a Hugging Face model's directory: it has no config.json", file=sys.stderr)
        return 1
    template, where = files.chat_template(src)
    if not template:
        # academia train lays each example out with it, and every server prompts with it (FS-15).
        print(f"academia pack: no chat template in {where}", file=sys.stderr)
        return 1
    if not any(p.suffix == ".safetensors" for p in files.hf_files(src)):
        print(f"academia pack: {src} holds no *.safetensors", file=sys.stderr)
        return 1
    keep = temporary.Keep()
    try:
        try:
            model = keep.scratch(files.scratch_bases()) / files.GGUF
        except OSError as e:
            print(f"academia pack: {e.strerror or e}", file=sys.stderr)
            return 1
        gguf.convert(src, model, gguf_type, run=lambda command, env=None: gguf.run_alone(command, env, keep))
        files.write_artifact(out, src, model, files.manifest("pack", base=None, ggufType=gguf_type.lower()))
    except RuntimeError as e:
        print(f"academia pack: {e}", file=sys.stderr)
        return 1
    finally:
        keep.close()
    print(f"academia pack: wrote {out}")
    return 0
