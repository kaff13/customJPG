"""Re-export an original best checkpoint using its exact saved provenance."""

import argparse
from pathlib import Path
import torch
from qcodec.fixed_cnn import export_fixed
from qcodec.fixed_qnn import export_fixed_qnn
from qcodec.models import catalog, load_model
from qcodec.quaternion_predictor import build_predictor


def export_original(run, checkpoints, output):
    record = catalog()[run]
    state = torch.load(Path(checkpoints) / run / "best.pt", map_location="cpu", weights_only=True)
    model = build_predictor(record["kind"], record["width"])
    model.load_state_dict(state["state_dict"])
    original = load_model(run)
    result = (export_fixed_qnn if record["kind"] == "qnn" else export_fixed)(
        model, original.provenance
    )
    if result.to_bytes() != original.to_bytes():
        raise ValueError("Export differs from packaged original model")
    Path(output).write_bytes(result.to_bytes())
    return result.sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoints", type=Path, default=Path("models/checkpoints"))
    a = p.parse_args()
    print(export_original(a.run, a.checkpoints, a.output))


if __name__ == "__main__":
    main()
