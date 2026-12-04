"""Measure compressed sizes and exact RGB decoding on a supplied PNG folder."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from qcodec.baseline import encode_array
from qcodec.classic_codecs import encode_gzip, decode_gzip, encode_png, decode_png
from qcodec.datasets import load_rgb_png, pixel_sha256, sha256_file
from qcodec.hybrid import encode_hybrid, decode_hybrid, encode_raw_zstd, decode_raw_zstd
from qcodec.models import catalog, load_model
from qcodec.neural_codec import encode_neural, decode_neural, external_neural_archive
from qcodec.probabilistic import encode_probabilistic, decode_probabilistic, with_external_model


def variants():
    return (
        [f"gzip_l{n}" for n in [1, 6, 9]]
        + [f"zstd_l{n}" for n in [1, 3, 9, 19]]
        + [f"png_l{n}" for n in [6, 9]]
        + ["hybrid_zstd_l3", "table_global", "table_channel", "table_base_activity"]
        + ["qhn_" + name for name, r in catalog().items() if r["kind"] != "table"]
    )


def encode(pixels, name, base):
    if name.startswith("gzip_"):
        archive = encode_gzip(pixels, int(name.split("_l")[1]))
        restored = decode_gzip(archive)
    elif name.startswith("zstd_"):
        archive = encode_raw_zstd(pixels, zstd_level=int(name.split("_l")[1]))
        restored = decode_raw_zstd(archive)
    elif name.startswith("png_"):
        archive = encode_png(pixels, int(name.split("_l")[1]))
        restored = decode_png(archive)
    elif name == "hybrid_zstd_l3":
        archive = encode_hybrid(pixels)[0]
        restored = decode_hybrid(archive)
    else:
        model = load_model(name[4:] if name.startswith("qhn_") else name)
        neural = name.startswith("qhn_")
        encoder = encode_neural if neural else encode_probabilistic
        decoder = decode_neural if neural else decode_probabilistic
        embedded = encoder(pixels, model, base_archive=base)[0]
        external = (external_neural_archive if neural else with_external_model)(embedded)
        restored = decoder(external, model=model)
        if not np.array_equal(decoder(embedded), pixels):
            raise RuntimeError("Embedded RGB roundtrip failed")
        return (
            external,
            embedded,
            restored,
            len(model.to_bytes()),
            model.sha256 if neural else hashlib.sha256(model.to_bytes()).hexdigest(),
        )
    return archive, archive, restored, 0, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True, help="Directory with RGB8 PNG images")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--variants", nargs="+", choices=variants(), default=variants())
    p.add_argument("--limit", type=int)
    p.add_argument("--save-archives", action="store_true")
    a = p.parse_args()
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    if a.output.exists():
        p.error("Choose a new output file; benchmark evidence is not overwritten")
    sources = sorted(a.images.glob("*.png"))
    if not sources:
        p.error("The image directory contains no PNG files")
    if a.limit is not None:
        sources = sources[: a.limit]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as stream:
        for source in sources:
            pixels = load_rgb_png(source)
            source_sha = sha256_file(source)
            rgb_sha = pixel_sha256(pixels)
            base = encode_array(pixels, entropy="rle_huffman")[0]
            for name in a.variants:
                external, embedded, restored, model_bytes, model_sha = encode(pixels, name, base)
                if not np.array_equal(restored, pixels):
                    raise RuntimeError("RGB roundtrip failed")
                record = {
                    "id": source.stem,
                    "source_sha256": source_sha,
                    "pixel_sha256": rgb_sha,
                    "variant": name,
                    "pixels": pixels.shape[0] * pixels.shape[1],
                    "archive_bytes": len(external),
                    "standalone_bytes": len(embedded),
                    "model_bytes": model_bytes,
                    "model_sha256": model_sha,
                    "archive_sha256": hashlib.sha256(external).hexdigest(),
                    "exact": True,
                }
                stream.write(json.dumps(record) + "\n")
                stream.flush()
                if a.save_archives:
                    folder = a.output.parent / "archives"
                    folder.mkdir(exist_ok=True)
                    prefix = source.stem + "__" + name
                    (folder / (prefix + ".external.bin")).write_bytes(external)
                    (folder / (prefix + ".embedded.bin")).write_bytes(embedded)
                print(f"{source.stem}: {name}, {len(external)} bytes, exact", flush=True)
    (a.output.with_suffix(".scope.json")).write_text(
        json.dumps(
            {
                "images": len(sources),
                "variants": a.variants,
                "subset": a.limit is not None,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
