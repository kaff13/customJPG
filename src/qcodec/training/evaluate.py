"""Evaluate an exported CNN/QNN on checked prepared validation crops."""

import argparse
import json
from pathlib import Path
import numpy as np
from qcodec.datasets import read_manifest, sha256_file
from qcodec.hybrid import restore_pixels
from qcodec.models import load_model
from qcodec.neural_codec import encode_neural, decode_neural, external_neural_archive


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--corpus", type=Path, default=Path("runs/corpus"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("Choose a new output file")
    model = load_model(a.model)
    rows = read_manifest(a.corpus / "manifest.jsonl")
    records = []
    pixels = 0
    shared = 0
    embedded = 0
    for row in rows:
        if row["split"] != "validation":
            continue
        file = a.corpus / row["file"]
        if file.parent.resolve() != a.corpus.resolve() or sha256_file(file) != row["sha256"]:
            raise ValueError("Changed corpus cache")
        with np.load(file, allow_pickle=False) as cache:
            base = cache["base"].tobytes()
            image = restore_pixels(cache["x0"], cache["residual"])
        data = encode_neural(image, model, base_archive=base)[0]
        external = external_neural_archive(data)
        if not np.array_equal(decode_neural(data), image) or not np.array_equal(
            decode_neural(external, model=model), image
        ):
            raise RuntimeError("RGB roundtrip failed")
        count = image.shape[0] * image.shape[1]
        pixels += count
        shared += len(external)
        embedded += len(data)
        records.append(
            {
                "id": row["id"],
                "archive_bytes": len(external),
                "standalone_bytes": len(data),
                "pixels": count,
                "exact": True,
            }
        )
    if not records:
        raise ValueError("No internal validation samples")
    result = {
        "images": len(records),
        "model_sha256": model.sha256,
        "shared_bpp": 8 * (shared + len(model.to_bytes())) / pixels,
        "standalone_bpp": 8 * embedded / pixels,
        "rows": records,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
