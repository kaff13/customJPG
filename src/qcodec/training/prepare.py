"""Prepare fixed DIV2K crops and residual caches directly from an RGB PNG folder."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from qcodec.baseline import encode_array
from qcodec.base_reference import decode_base, WHT_PROFILE
from qcodec.datasets import (
    crop_pixels,
    crop_window,
    load_rgb_png,
    pixel_sha256,
    sha256_file,
    split_training_ids,
)
from qcodec.hybrid import compute_residual


def prepare(images, output, *, validation_count=100, seed=20261202, limit_per_split=None):
    sources = sorted(Path(images).glob("*.png"))
    if not sources:
        raise ValueError("The image directory contains no PNG files")
    identifiers = {f"div2k:{path.stem}": path for path in sources}
    splits = split_training_ids(identifiers, validation_count, seed)
    if limit_per_split is not None and limit_per_split < 1:
        raise ValueError("limit must be positive")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new or empty corpus output directory")
    output.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "validation": 0}
    index = []
    seen_sources = {}
    for identifier, source in identifiers.items():
        split = splits[identifier]
        if limit_per_split is not None and counts[split] >= limit_per_split:
            continue
        source_sha = sha256_file(source)
        if source_sha in seen_sources and seen_sources[source_sha] != split:
            raise ValueError("Duplicate source image crosses train/validation")
        seen_sources[source_sha] = split
        pixels = load_rgb_png(source)
        window = crop_window(
            *pixels.shape[:2],
            256,
            8,
            identifier=identifier,
            seed=seed,
            center=(split == "validation"),
        )
        pixels = crop_pixels(pixels, window)
        base = encode_array(pixels, transform="wht", quality=100, entropy="rle_huffman")[0]
        x0 = decode_base(base, WHT_PROFILE)
        residual = compute_residual(pixels, x0)
        name = identifier.replace(":", "_") + ".npz"
        path = output / name
        np.savez(path, base=np.frombuffer(base, dtype=np.uint8), x0=x0, residual=residual)
        index.append(
            {
                "id": identifier,
                "split": split,
                "file": name,
                "sha256": sha256_file(path),
                "source_sha256": source_sha,
                "window": window,
                "base_sha256": hashlib.sha256(base).hexdigest(),
                "base_pixel_sha256": pixel_sha256(x0),
                "pixel_sha256": pixel_sha256(pixels),
            }
        )
        counts[split] += 1
    if not all(counts.values()):
        raise ValueError("Both train and validation must be nonempty")
    (output / "manifest.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in index)
    )
    (output / "provenance.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "counts": counts,
                "validation_count": validation_count,
                "subset": limit_per_split is not None,
                "base": "wht-rational-v1 / 8x8 / quality=100",
            },
            indent=2,
        )
        + "\n"
    )
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="DIV2K_train_HR PNG directory")
    parser.add_argument("--output", type=Path, default=Path("runs/corpus"))
    parser.add_argument("--validation-count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--limit-per-split", type=int, help="Small development subset")
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(
                args.images,
                args.output,
                validation_count=args.validation_count,
                seed=args.seed,
                limit_per_split=args.limit_per_split,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
