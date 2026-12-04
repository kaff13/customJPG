"""Fit the three non-neural residual models using training crops only."""

import argparse
import json
from pathlib import Path

import numpy as np

from qcodec.datasets import read_manifest, sha256_file
from qcodec.residual_model import CONTEXTS, ALPHABET, histogram, fit_histogram_models


def load_cache(corpus, row):
    path = corpus / row["file"]
    if path.parent.resolve() != corpus.resolve() or sha256_file(path) != row["sha256"]:
        raise ValueError("Invalid or changed residual cache")
    with np.load(path, allow_pickle=False) as cache:
        return cache["residual"], cache["x0"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("runs/corpus"))
    parser.add_argument("--output", type=Path, default=Path("runs/tables"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    rows = read_manifest(args.corpus / "manifest.jsonl")
    if any(row["split"] not in ("train", "validation") for row in rows):
        raise ValueError("Test data in training corpus")
    if not all(any(row["split"] == split for row in rows) for split in ("train", "validation")):
        raise ValueError("Both training and internal validation crops are required")
    counts = {kind: np.zeros((n, ALPHABET), dtype=np.int64) for kind, n in CONTEXTS.items()}
    for row in rows:
        if row["split"] == "train":
            residual, base = load_cache(args.corpus, row)
            for kind in counts:
                counts[kind] += histogram(residual, base, kind)
    models = fit_histogram_models(
        counts,
        {
            "recipe": "coursework-portable-tables-v1",
            "corpus_sha256": sha256_file(args.corpus / "manifest.jsonl"),
            "fit_split": "train",
            "train_images": sum(row["split"] == "train" for row in rows),
        },
    )
    bits = dict.fromkeys(models, 0.0)
    components = 0
    for row in rows:
        if row["split"] == "validation":
            residual, base = load_cache(args.corpus, row)
            components += residual.size
            for kind, model in models.items():
                bits[kind] += model.nll_bits(residual, base)
    args.output.mkdir(parents=True)
    result = {}
    for kind, model in models.items():
        path = args.output / f"table_{kind}.qpm"
        path.write_bytes(model.to_bytes())
        result[kind] = {
            "file": path.name,
            "model_sha256": model.sha256,
            "validation_bpsp": bits[kind] / components,
        }
    (args.output / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
