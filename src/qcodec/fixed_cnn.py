"""Exact CPU deployment profile: Q12 weights, activation units 1/255, int64 sums.

Floating point is used only when exporting a trained model and constructing
its codebook. A saved QNC1 decoder uses integer operations and stored CDFs.
"""

from dataclasses import dataclass, field
import hashlib
import json
import struct
import numpy as np
import zstandard as zstd
from numpy.lib.stride_tricks import sliding_window_view
from .arithmetic import checked_cdfs
from .cnn_features import base_features

PROFILE = "cnn-q12-a255-v1"
WEIGHT_SCALE = 4096
ACT_MAX = 32767
GRID_START, GRID_STEP, GRID_SIZE = -177, 20, 64


def scale_codebook():
    scales = np.exp((GRID_START + GRID_STEP * np.arange(GRID_SIZE)) / 255)
    boundaries = np.arange(-255, 257, dtype=np.float64) - 0.5
    delta = boundaries[None, :] - 0.5
    cdf = np.where(
        delta <= 0,
        0.5 * np.exp(np.minimum(delta / scales[:, None], 0)),
        1 - 0.5 * np.exp(np.minimum(-delta / scales[:, None], 0)),
    )
    cdf[:, 0], cdf[:, -1] = 0, 1
    probabilities = np.diff(cdf, axis=1)
    result = np.zeros((GRID_SIZE, 512), dtype=np.uint32)
    for i, probabilities_row in enumerate(probabilities):
        products = probabilities_row * (65536 - 511)
        frequencies = np.floor(products).astype(np.int64) + 1
        left = 65536 - int(frequencies.sum())
        order = np.lexsort((np.arange(511), -(products - np.floor(products))))
        frequencies[order[:left]] += 1
        result[i, 1:] = np.cumsum(frequencies, dtype=np.uint32)
    return result


def fixed_convolution(x, weight, bias, *, relu, chunk_rows=16):
    """HWC activations, OIkk weights; bounded int64 products, exact row tiling."""
    x = np.asarray(x)
    if x.dtype.kind != "i" or x.ndim != 3 or np.any(x < -ACT_MAX) or np.any(x > ACT_MAX):
        raise ValueError("Invalid fixed CNN activation")
    weight, bias = np.asarray(weight), np.asarray(bias)
    out, channels, k, k2 = weight.shape
    if channels != x.shape[2] or k not in (1, 3) or k != k2 or bias.shape != (out,):
        raise ValueError("Invalid fixed CNN convolution shape")
    if (
        weight.dtype != np.int16
        or bias.dtype != np.int64
        or np.any(bias < -(10**12))
        or np.any(bias > 10**12)
        or type(chunk_rows) is not int
        or chunk_rows < 1
    ):
        raise ValueError("Invalid fixed CNN weights/bias/chunk size")
    # These profile limits keep each possible dot product far inside int64.
    if channels > 64 or out > 64:
        raise ValueError("Fixed CNN channel bound exceeded")
    h, w = x.shape[:2]
    pad = k // 2
    padded = np.pad(x, ((pad, pad), (pad, pad), (0, 0)))
    matrix = weight.reshape(out, -1).astype(np.int64).T
    output = np.empty((h, w, out), dtype=np.int16)
    for top in range(0, h, chunk_rows):
        rows = min(chunk_rows, h - top)
        windows = sliding_window_view(padded[top : top + rows + 2 * pad], (k, k), axis=(0, 1))
        patches = windows.reshape(rows * w, -1).astype(np.int64)
        acc = patches @ matrix + bias
        rounded = (acc + WEIGHT_SCALE // 2) // WEIGHT_SCALE  # ties toward +infinity
        if relu:
            rounded = np.clip(rounded, 0, ACT_MAX)
        else:
            rounded = np.clip(rounded, -ACT_MAX, ACT_MAX)
        output[top : top + rows] = rounded.reshape(rows, w, out).astype(np.int16)
    return output


@dataclass(frozen=True)
class FixedCNN:
    profile = PROFILE
    model_kind = "fixed_cnn"
    width: int
    weights: tuple
    biases: tuple
    cdfs: np.ndarray
    provenance: dict
    _encoded: bytes | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if type(self.width) is not int or self.width not in (4, 8, 16, 32, 64):
            raise ValueError("Unsupported fixed CNN width")
        shapes = ((self.width, 4, 3, 3), (self.width, self.width, 3, 3), (3, self.width, 1, 1))
        if len(self.weights) != 3 or len(self.biases) != 3:
            raise ValueError("Expected three CNN layers")
        for weight, bias, shape in zip(self.weights, self.biases, shapes):
            if (
                weight.dtype != np.int16
                or weight.shape != shape
                or bias.dtype != np.int64
                or bias.shape != (shape[0],)
            ):
                raise ValueError("Wrong fixed CNN tensor shape/dtype")
            if np.any(bias < -(10**12)) or np.any(bias > 10**12):
                raise ValueError("Fixed CNN bias exceeds int64 profile bounds")
            weight.flags.writeable = False
            bias.flags.writeable = False
        checked = checked_cdfs(self.cdfs).astype(np.uint32)
        if checked.shape != (GRID_SIZE, 512):
            raise ValueError("Wrong neural scale codebook shape")
        checked.flags.writeable = False
        object.__setattr__(self, "cdfs", checked)

    def predict(self, base, *, return_logits=False, chunk_rows=16):
        x = base_features(base)
        for i in range(3):
            x = fixed_convolution(
                x, self.weights[i], self.biases[i], relu=i < 2, chunk_rows=chunk_rows
            )
        contexts = np.clip(
            (x.astype(np.int32) - GRID_START + GRID_STEP // 2) // GRID_STEP, 0, GRID_SIZE - 1
        ).astype(np.uint8)
        return (contexts.reshape(-1), x) if return_logits else contexts.reshape(-1)

    def to_bytes(self):
        # A loaded file keeps its byte identity across zstd encoder versions.
        if self._encoded is not None:
            return self._encoded
        raw = b"".join(
            w.astype("<i2").tobytes() + b.astype("<i8").tobytes()
            for w, b in zip(self.weights, self.biases)
        )
        raw += self.cdfs.astype("<u4").tobytes()
        header = dict(
            version=1,
            profile=PROFILE,
            width=self.width,
            grid_start=GRID_START,
            grid_step=GRID_STEP,
            grid_size=GRID_SIZE,
            weight_scale=WEIGHT_SCALE,
            activation_scale=255,
            raw_bytes=len(raw),
            compression="zstd",
            provenance=self.provenance,
        )
        metadata = json.dumps(
            header, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("ascii")
        frame = zstd.ZstdCompressor(level=3, write_content_size=True, write_checksum=True).compress(
            raw
        )
        encoded = b"QNC1" + struct.pack("<I", len(metadata)) + metadata + frame
        object.__setattr__(self, "_encoded", encoded)
        return encoded

    @classmethod
    def from_bytes(cls, data):
        if len(data) < 8 or data[:4] != b"QNC1":
            raise ValueError("Invalid QNC1 model")
        size = struct.unpack_from("<I", data, 4)[0]
        if not 0 < size <= 65_536 or 8 + size > len(data):
            raise ValueError("Invalid QNC1 metadata length")
        try:
            h = json.loads(data[8 : 8 + size])
            constants = dict(
                version=1,
                profile=PROFILE,
                grid_start=GRID_START,
                grid_step=GRID_STEP,
                grid_size=GRID_SIZE,
                weight_scale=WEIGHT_SCALE,
                activation_scale=255,
                compression="zstd",
            )
            if any(type(h[k]) is not type(v) or h[k] != v for k, v in constants.items()):
                raise ValueError("Unsupported neural model profile")
            width = h["width"]
            if type(width) is not int or width not in (4, 8, 16, 32, 64):
                raise ValueError("Invalid neural width")
            shapes = ((width, 4, 3, 3), (width, width, 3, 3), (3, width, 1, 1))
            expected = (
                sum(int(np.prod(shape)) * 2 + shape[0] * 8 for shape in shapes)
                + GRID_SIZE * 512 * 4
            )
            if h["raw_bytes"] != expected or zstd.frame_content_size(data[8 + size :]) != expected:
                raise ValueError("Neural model decompressed length mismatch")
            raw = zstd.ZstdDecompressor().decompress(
                data[8 + size :], max_output_size=expected, allow_extra_data=False
            )
            weights, biases, offset = [], [], 0
            for shape in shapes:
                count = int(np.prod(shape))
                weights.append(
                    np.frombuffer(raw, dtype="<i2", count=count, offset=offset)
                    .reshape(shape)
                    .astype(np.int16)
                )
                offset += count * 2
                biases.append(
                    np.frombuffer(raw, dtype="<i8", count=shape[0], offset=offset).astype(np.int64)
                )
                offset += shape[0] * 8
            cdfs = np.frombuffer(raw, dtype="<u4", offset=offset).reshape(GRID_SIZE, 512)
            return cls(width, tuple(weights), tuple(biases), cdfs, h["provenance"], bytes(data))
        except (KeyError, TypeError, json.JSONDecodeError, zstd.ZstdError) as exc:
            raise ValueError("Malformed QNC1 model") from exc

    @property
    def sha256(self):
        return hashlib.sha256(self.to_bytes()).hexdigest()


def export_fixed(model, provenance):
    weights, biases = [], []
    for layer in (model.first, model.second, model.head):
        w = np.rint(layer.weight.detach().cpu().numpy().astype(np.float64) * WEIGHT_SCALE)
        if not np.all(np.isfinite(w)) or np.any(np.abs(w) > 32767):
            raise ValueError("Trained weight exceeds Q12 int16 range")
        b = np.rint(layer.bias.detach().cpu().numpy().astype(np.float64) * 255 * WEIGHT_SCALE)
        if not np.all(np.isfinite(b)) or np.any(b < -(10**12)) or np.any(b > 10**12):
            raise ValueError("Trained bias exceeds the fixed-point profile")
        weights.append(w.astype(np.int16))
        biases.append(b.astype(np.int64))
    return FixedCNN(model.width, tuple(weights), tuple(biases), scale_codebook(), provenance)


def load_neural_model(data):
    if data[:4] == b"QQN1":
        from .fixed_qnn import FixedQNN

        return FixedQNN.from_bytes(data)
    return FixedCNN.from_bytes(data)
