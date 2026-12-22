"""academia's command line: serve, pack, validate and probe (DESIGN.md, "The commands")."""
import argparse
import sys

from academia import __version__


def parser():
    from academia import gguf
    p = argparse.ArgumentParser(prog="academia", description="Trains models and judges with them, as the tools of an "
                                                             "MCP server, and packs weights artifacts.")
    p.add_argument("--version", action="version", version=f"academia {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("serve", help="an MCP server whose tools are train, pretrain, answer, validate, view and cancel: "
                                 "on standard input and output, or with --http at an address", add_help=False)

    pk = sub.add_parser("pack", help="make a weights artifact from a Hugging Face model's files")
    pk.add_argument("hf_dir")
    pk.add_argument("out")
    pk.add_argument("--gguf-type", default=gguf.DEFAULT)

    sub.add_parser("validate", help="name every example train, or the text item pretrain, would refuse",
                   add_help=False)

    sub.add_parser("probe", help="exit 0 when PyTorch sees a device of the image's backend that computes as the CPU does")
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "serve":
        from academia import serve
        return serve.main(argv[1:])
    if argv and argv[0] == "validate":
        # A parser of its own, which exits 3, never argparse's 2 (FS-50).
        from academia import validate
        return validate.main(argv[1:])
    args = parser().parse_args(argv)
    if args.command == "pack":
        from academia.pack import pack
        return pack(args.hf_dir, args.out, args.gguf_type)
    from academia.probe import probe
    return probe()


if __name__ == "__main__":
    sys.exit(main())
