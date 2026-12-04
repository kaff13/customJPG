"""Checksummed, packaged inference models; PyTorch is not needed to load them."""

import hashlib
from importlib.resources import files
import json
from pathlib import Path


def catalog():
    return json.loads(files(__package__).joinpath("catalog.json").read_text())["models"]


def model_bytes(spec="qnn32"):
    """Resolve a bundled alias/run name or an explicit model file."""
    spec = str(spec)
    if Path(spec).is_file():
        return Path(spec).read_bytes()
    alias = {
        "qnn32": "qnn32_s20261202",
        "cnn32": "cnn32_s20261202",
        "cnn16": "cnn16_s20261202",
        "table": "table_base_activity",
    }
    key = alias.get(spec, spec)
    records = catalog()
    if key not in records:
        raise ValueError(f"Unknown model {spec!r}; use qcodec models or provide a model path")
    record = records[key]
    data = files(__package__).joinpath("data", record["file"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != record["model_sha256"]:
        raise ValueError(f"Bundled model checksum mismatch: {key}")
    return data


def load_model(spec="qnn32"):
    from ..fixed_cnn import load_neural_model
    from ..residual_model import ResidualModel

    data = model_bytes(spec)
    return ResidualModel.from_bytes(data) if data[:4] == b"QPM1" else load_neural_model(data)


def find_model(digest):
    for name, record in catalog().items():
        if record["model_sha256"] == digest:
            return load_model(name)
    raise ValueError("This archive requires an external model; provide --model PATH")
