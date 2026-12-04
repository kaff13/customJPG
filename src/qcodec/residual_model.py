"""Train-only histogram priors with deterministic full-support integer CDFs."""

from dataclasses import dataclass
import hashlib
import json
import struct
import numpy as np
from .arithmetic import TOTAL, checked_cdfs
from .hybrid import _rgb

ALPHABET = 511
CONTEXTS = {"global": 1, "channel": 3, "base_activity": 24}
THRESHOLDS = np.array([2, 4, 8, 16, 32, 64, 128], dtype=np.int16)


def residual_symbols(residual):
    residual = np.asarray(residual)
    if residual.dtype.kind != "i" or residual.dtype.itemsize != 2:
        raise ValueError("Expected int16 residual")
    if residual.size and (residual.min() < -255 or residual.max() > 255):
        raise ValueError("Residual outside [-255,255]")
    return (residual.astype(np.int32) + 255).reshape(-1)


def context_indices(base, kind):
    base = _rgb(base)
    if kind not in CONTEXTS:
        raise ValueError("Unknown residual context model")
    if kind == "global":
        return np.zeros(base.size, dtype=np.uint8)
    channel = np.broadcast_to(np.arange(3, dtype=np.uint8), base.shape)
    if kind == "channel":
        return channel.reshape(-1).copy()
    values = base.astype(np.int16)
    left = np.pad(values, ((0, 0), (1, 0), (0, 0)), mode="edge")[:, :-1]
    top = np.pad(values, ((1, 0), (0, 0), (0, 0)), mode="edge")[:-1]
    activity = np.maximum(np.abs(values - left), np.abs(values - top)).max(axis=2)
    buckets = np.searchsorted(THRESHOLDS, activity, side="right").astype(np.uint8)
    return (buckets[:, :, None] * 3 + channel).reshape(-1)


def histogram(residual, base, kind):
    if np.asarray(residual).shape != np.asarray(base).shape:
        raise ValueError("Residual/base shape mismatch")
    symbols = residual_symbols(residual)
    contexts = context_indices(base, kind)
    return (
        np.bincount(
            contexts.astype(np.int32) * ALPHABET + symbols, minlength=CONTEXTS[kind] * ALPHABET
        )
        .reshape(CONTEXTS[kind], ALPHABET)
        .astype(np.int64)
    )


def counts_to_cdfs(counts):
    counts = np.asarray(counts)
    if (
        counts.ndim != 2
        or counts.shape[1] != ALPHABET
        or counts.dtype.kind not in "iu"
        or np.any(counts < 0)
    ):
        raise ValueError("Expected nonnegative integer counts for 511 residual symbols")
    cdfs = np.zeros((counts.shape[0], ALPHABET + 1), dtype=np.uint32)
    # Python-int products avoid overflow; deterministic ties favor smaller symbol.
    for index, row in enumerate(counts):
        weights = [int(x) + 1 for x in row]  # Laplace pseudocount
        total = sum(weights)
        products = [x * (TOTAL - ALPHABET) for x in weights]
        frequencies = [1 + x // total for x in products]  # reserve one count per symbol
        left = TOTAL - sum(frequencies)
        order = sorted(range(ALPHABET), key=lambda s: (-(products[s] % total), s))
        for symbol in order[:left]:
            frequencies[symbol] += 1
        cdfs[index, 1:] = np.cumsum(frequencies, dtype=np.uint32)
    return cdfs


def empirical_entropy_bits(counts):
    counts = np.asarray(counts, dtype=np.float64)
    totals = counts.sum(axis=1, keepdims=True)
    probabilities = np.divide(counts, totals, out=np.zeros_like(counts), where=totals != 0)
    logp = np.zeros_like(probabilities)
    np.log2(probabilities, out=logp, where=probabilities > 0)
    return float(-(counts * logp).sum())


@dataclass(frozen=True)
class ResidualModel:
    kind: str
    cdfs: np.ndarray
    provenance: dict

    def __post_init__(self):
        if self.kind not in CONTEXTS:
            raise ValueError("Unknown model kind")
        checked = checked_cdfs(self.cdfs)
        if checked.shape != (CONTEXTS[self.kind], ALPHABET + 1):
            raise ValueError("Wrong residual model shape")
        checked = checked.astype(np.uint32)
        checked.flags.writeable = False
        object.__setattr__(self, "cdfs", checked)

    def to_bytes(self):
        metadata = dict(
            version=1,
            kind=self.kind,
            alphabet=ALPHABET,
            residual_offset=255,
            total=TOTAL,
            context_version=1,
            provenance=self.provenance,
        )
        header = json.dumps(
            metadata, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("ascii")
        return b"QPM1" + struct.pack("<I", len(header)) + header + self.cdfs.astype("<u4").tobytes()

    @classmethod
    def from_bytes(cls, data):
        if len(data) < 8 or data[:4] != b"QPM1":
            raise ValueError("Invalid probability model header")
        size = struct.unpack_from("<I", data, 4)[0]
        if not 0 < size <= 65_536 or 8 + size > len(data):
            raise ValueError("Invalid probability model metadata length")
        try:
            meta = json.loads(data[8 : 8 + size])
            for key, value in dict(
                version=1, alphabet=ALPHABET, residual_offset=255, total=TOTAL, context_version=1
            ).items():
                if type(meta[key]) is not int or meta[key] != value:
                    raise ValueError("Unsupported probability model version")
            kind = meta["kind"]
            if kind not in CONTEXTS or not isinstance(meta["provenance"], dict):
                raise ValueError("Invalid probability model metadata")
            if len(data) - 8 - size != CONTEXTS[kind] * (ALPHABET + 1) * 4:
                raise ValueError("Wrong probability table length")
            cdfs = np.frombuffer(data[8 + size :], dtype="<u4").reshape(
                CONTEXTS[kind], ALPHABET + 1
            )
            return cls(kind, cdfs, meta["provenance"])
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("Malformed probability model") from exc

    @property
    def sha256(self):
        return hashlib.sha256(self.to_bytes()).hexdigest()

    def nll_bits(self, residual, base):
        counts = histogram(residual, base, self.kind)
        frequencies = np.diff(self.cdfs.astype(np.int64), axis=1)
        return float((counts * (16 - np.log2(frequencies))).sum())


def fit_histogram_models(counts, provenance):
    if set(counts) != set(CONTEXTS):
        raise ValueError("Expected all three fixed context configurations")
    return {
        kind: ResidualModel(kind, counts_to_cdfs(counts[kind]), provenance) for kind in CONTEXTS
    }
