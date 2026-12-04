"""Train CNN/QNN with validation selection, resumable checkpoints and integer export."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from qcodec.cnn_features import base_features
from qcodec.datasets import read_manifest, sha256_file
from qcodec.fixed_cnn import export_fixed
from qcodec.fixed_qnn import export_fixed_qnn
from qcodec.neural_predictor import laplace_nll_bits
from qcodec.quaternion_predictor import build_predictor

SPECS = {"cnn32": ("cnn", 32), "cnn16": ("cnn", 16), "qnn32": ("qnn", 32)}


def device_for(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_corpus(directory):
    directory = Path(directory)
    rows = read_manifest(directory / "manifest.jsonl")
    data = {}
    if any(r["split"] not in ("train", "validation") for r in rows):
        raise ValueError("Test data in training corpus")
    for split in ("train", "validation"):
        features = []
        targets = []
        for row in rows:
            if row["split"] != split:
                continue
            path = directory / row["file"]
            if path.parent.resolve() != directory.resolve() or sha256_file(path) != row["sha256"]:
                raise ValueError("Invalid or changed residual cache")
            with np.load(path, allow_pickle=False) as cache:
                features.append(base_features(cache["x0"]))
                targets.append(cache["residual"])
        if not features:
            raise ValueError(f"Missing {split} samples")
        data[split] = (np.stack(features), np.stack(targets))
    return data


def tensors(pair, indices, device):
    x, y = pair
    x = (
        torch.from_numpy(x[indices].transpose(0, 3, 1, 2).copy()).to(device, dtype=torch.float32)
        / 255
    )
    y = torch.from_numpy(y[indices].transpose(0, 3, 1, 2).copy()).to(device, dtype=torch.float32)
    return x, y


@torch.no_grad()
def validate(model, pair, batch_size, device):
    model.eval()
    total = 0.0
    count = 0
    for start in range(0, len(pair[0]), batch_size):
        x, y = tensors(pair, slice(start, start + batch_size), device)
        loss = laplace_nll_bits(model(x), y)
        total += float(loss.sum().item())
        count += loss.numel()
    return total / count


def learning_check(kind, width, pair, seed, device):
    """Independent diagnostic; reset the seed before creating the actual model."""
    torch.manual_seed(seed)
    model = build_predictor(kind, width).to(device)
    small = (pair[0][:2, :64, :64], pair[1][:2, :64, :64])
    x, y = tensors(small, slice(None), device)
    with torch.no_grad():
        before = float(laplace_nll_bits(model(x), y).mean().item())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0)
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        loss = laplace_nll_bits(model(x), y).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite diagnostic loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
    with torch.no_grad():
        after = float(laplace_nll_bits(model(x), y).mean().item())
    if not after < before - 0.03:
        raise RuntimeError("One-batch learning check failed")
    return {"before": before, "after": after, "steps": 40}


def train(config, corpus, output, *, device="auto", resume=False, skip_learning_check=False):
    device = device_for(device)
    data = load_corpus(corpus)
    config_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    corpus_id = sha256_file(Path(corpus) / "manifest.jsonl")
    output = Path(output)
    reports = []
    torch.set_num_threads(config.get("cpu_threads", 4))
    for seed in config["seeds"]:
        for name in config["models"]:
            kind, width = SPECS[name]
            run = f"{name}_s{seed}"
            folder = output / run
            if folder.exists() and not resume:
                raise ValueError(f"Run exists: {folder}; use --resume or a new output")
            folder.mkdir(parents=True, exist_ok=True)
            check = None
            if not skip_learning_check and not (folder / "last.pt").exists():
                check = learning_check(kind, width, data["train"], seed, device)
            torch.manual_seed(seed)
            model = build_predictor(kind, width).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
            )
            first = 1
            best = float("inf")
            history = []
            if resume and (folder / "last.pt").exists():
                state = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
                if (state["config_sha256"], state["corpus_sha256"]) != (config_id, corpus_id):
                    raise ValueError("Cannot resume with different data or configuration")
                model.load_state_dict(state["state_dict"])
                optimizer.load_state_dict(state["optimizer"])
                first = state["epoch"] + 1
                best = state["best_nll"]
                history = state["history"]
            else:
                history.append(
                    {
                        "epoch": 0,
                        "validation_bpsp": validate(
                            model, data["validation"], config["batch_size"], device
                        ),
                        "train_bpsp": None,
                    }
                )
            for epoch in range(first, config["epochs"] + 1):
                progress = (epoch - 1) / max(1, config["epochs"] - 1)
                lr = config["minimum_learning_rate"] + 0.5 * (
                    config["learning_rate"] - config["minimum_learning_rate"]
                ) * (1 + math.cos(math.pi * progress))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                order = np.random.default_rng(seed + epoch).permutation(len(data["train"][0]))
                total = 0.0
                elements = 0
                model.train()
                for start in range(0, len(order), config["batch_size"]):
                    x, y = tensors(
                        data["train"], order[start : start + config["batch_size"]], device
                    )
                    optimizer.zero_grad(set_to_none=True)
                    losses = laplace_nll_bits(model(x), y)
                    loss = losses.mean()
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite training loss")
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), config["gradient_clip"]
                    )
                    if not torch.isfinite(norm):
                        raise RuntimeError("Nonfinite training gradient")
                    optimizer.step()
                    total += float(losses.detach().sum().item())
                    elements += losses.numel()
                val = validate(model, data["validation"], config["batch_size"], device)
                history.append(
                    {
                        "epoch": epoch,
                        "train_bpsp": total / elements,
                        "validation_bpsp": val,
                        "lr": lr,
                    }
                )
                state = {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "epoch": epoch,
                    "kind": kind,
                    "width": width,
                    "seed": seed,
                    "config_sha256": config_id,
                    "corpus_sha256": corpus_id,
                }
                if val < best:
                    best = val
                    torch.save(state, folder / "best.pt")
                torch.save(
                    {
                        **state,
                        "optimizer": optimizer.state_dict(),
                        "best_nll": best,
                        "history": history,
                    },
                    folder / "last.pt",
                )
                (folder / "history.json").write_text(json.dumps(history, indent=2) + "\n")
                print(f"{run} {epoch}/{config['epochs']}: validation={val:.6f}", flush=True)
            state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
            selected = build_predictor(kind, width)
            selected.load_state_dict(state["state_dict"])
            provenance = {
                "seed": seed,
                "kind": kind,
                "width": width,
                "selected_epoch": state["epoch"],
                "config_sha256": config_id,
                "corpus_sha256": corpus_id,
                "recipe": "coursework-portable-v1",
            }
            fixed = (export_fixed_qnn if kind == "qnn" else export_fixed)(selected, provenance)
            path = folder / ("model.qqn" if kind == "qnn" else "model.qnc")
            path.write_bytes(fixed.to_bytes())
            report = {
                "run": run,
                "device": str(device),
                "selected_epoch": state["epoch"],
                "best_validation_bpsp": best,
                "model_sha256": sha256_file(path),
                "model_bytes": path.stat().st_size,
                "learning_check": check,
            }
            (folder / "training.json").write_text(json.dumps(report, indent=2) + "\n")
            reports.append(report)
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/training.json"))
    p.add_argument("--corpus", type=Path, default=Path("runs/corpus"))
    p.add_argument("--output", type=Path, default=Path("runs/training"))
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--skip-learning-check",
        action="store_true",
        help="Development runs only; disables the independent diagnostic",
    )
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    print(
        json.dumps(
            train(
                config,
                a.corpus,
                a.output,
                device=a.device,
                resume=a.resume,
                skip_learning_check=a.skip_learning_check,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
