"""File interface to the installed codec, independent of the current directory."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile

from PIL import Image

from . import __version__
from .api import compress_array, decompress_array, inspect_archive, verify_archive
from .datasets import load_rgb_png
from .models import catalog


def write_output(path, data, *, force=False):
    """Publish a complete file, preserving existing output unless --force is used."""
    path = Path(path)
    if not path.parent.is_dir():
        raise ValueError(f"Output directory does not exist: {path.parent}")
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        if force:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    except FileExistsError as exc:
        raise ValueError(f"Output exists: {path}; use --force to replace it") from exc
    finally:
        Path(temporary).unlink(missing_ok=True)


def make_parser():
    parser = argparse.ArgumentParser(description="Hadamard CNN/QNN lossless RGB8 image codec")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    enc = commands.add_parser("compress", help="Compress an RGB8 PNG; default: trained QNN-32")
    enc.add_argument("input", type=Path)
    enc.add_argument("output", type=Path)
    enc.add_argument(
        "--method", choices=["qnn32", "cnn32", "cnn16", "table", "hybrid"], default="qnn32"
    )
    enc.add_argument("--model", help="Bundled run name or an explicit model file")
    enc.add_argument(
        "--external-model",
        action="store_true",
        help="Store only the model hash; decoder needs the model",
    )
    enc.add_argument("--force", action="store_true")
    dec = commands.add_parser("decompress", help="Restore exact RGB pixels as PNG")
    dec.add_argument("input", type=Path)
    dec.add_argument("output", type=Path)
    dec.add_argument("--model")
    dec.add_argument("--force", action="store_true")
    show = commands.add_parser("inspect", help="Inspect stored metadata without decoding pixels")
    show.add_argument("input", type=Path)
    check = commands.add_parser(
        "verify", help="Decode and check RGB SHA; optionally compare with the original"
    )
    check.add_argument("input", type=Path)
    check.add_argument("--original", type=Path)
    check.add_argument("--model")
    commands.add_parser("models", help="List checksummed bundled inference models")
    return parser


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "models":
            result = catalog()
        else:
            if hasattr(args, "output") and args.input.resolve() == args.output.resolve():
                raise ValueError("Input and output must be different files")
            if args.command == "compress":
                data = compress_array(
                    load_rgb_png(args.input),
                    method=args.method,
                    model=args.model,
                    embed_model=not args.external_model,
                )
                write_output(args.output, data, force=args.force)
                info = inspect_archive(data)
                result = {
                    k: info[k]
                    for k in ("format", "width", "height", "archive_bytes", "archive_bpp")
                }
                result["output"] = str(args.output)
                result["model_storage"] = info.get("model_storage", "none")
            elif args.command == "decompress":
                if args.output.suffix.lower() != ".png":
                    raise ValueError("Use a .png output to preserve exact RGB pixels")
                pixels = decompress_array(args.input.read_bytes(), model=args.model)
                stream = BytesIO()
                Image.fromarray(pixels).save(stream, format="PNG")
                write_output(args.output, stream.getvalue(), force=args.force)
                result = {"lossless": True, "shape": list(pixels.shape), "output": str(args.output)}
            elif args.command == "inspect":
                result = inspect_archive(args.input.read_bytes())
            else:
                original = load_rgb_png(args.original) if args.original else None
                result = verify_archive(
                    args.input.read_bytes(), original=original, model=args.model
                )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (ValueError, OSError, MemoryError) as exc:
        parser.exit(2, f"qcodec: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
