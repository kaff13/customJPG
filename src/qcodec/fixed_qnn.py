"""QQN1 stores four Hamilton components; int64 execution shares the CNN profile."""

from dataclasses import dataclass
import json
import struct
import numpy as np
import zstandard as zstd
from .fixed_cnn import FixedCNN, WEIGHT_SCALE, GRID_START, GRID_STEP, GRID_SIZE, scale_codebook

Q_PROFILE = "qnn-q12-a255-v1"


def expand_hamilton(components):
    r, i, j, k = components
    if any(w.dtype != np.int16 or w.shape != r.shape or np.any(w == -32768) for w in components):
        raise ValueError("Expected four symmetric-range int16 Hamilton components")
    return np.concatenate(
        (
            np.concatenate((r, -i, -j, -k), axis=1),
            np.concatenate((i, r, -k, j), axis=1),
            np.concatenate((j, k, r, -i), axis=1),
            np.concatenate((k, -j, i, r), axis=1),
        ),
        axis=0,
    )


@dataclass(frozen=True)
class FixedQNN(FixedCNN):
    profile = Q_PROFILE
    model_kind = "fixed_qnn"
    components: tuple = ()

    def __post_init__(self):
        super().__post_init__()
        if self.width % 4 or len(self.components) != 2:
            raise ValueError("Invalid compact quaternion model")
        for index, components in enumerate(self.components):
            shape = (self.width // 4, 1 if index == 0 else self.width // 4, 3, 3)
            if len(components) != 4 or any(w.shape != shape for w in components):
                raise ValueError("Invalid quaternion component shape")
            expanded = expand_hamilton(components)
            if not np.array_equal(expanded, self.weights[index]):
                raise ValueError("Compact/expanded quaternion weights differ")
            for weight in components:
                weight.flags.writeable = False

    def to_bytes(self):
        if self._encoded is not None:
            return self._encoded
        streams = []
        for index, components in enumerate(self.components):
            streams.extend(w.astype("<i2").tobytes() for w in components)
            streams.append(self.biases[index].astype("<i8").tobytes())
        streams.extend(
            (
                self.weights[2].astype("<i2").tobytes(),
                self.biases[2].astype("<i8").tobytes(),
                self.cdfs.astype("<u4").tobytes(),
            )
        )
        raw = b"".join(streams)
        header = dict(
            version=1,
            profile=Q_PROFILE,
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
        meta = json.dumps(header, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "ascii"
        )
        frame = zstd.ZstdCompressor(level=3, write_content_size=True, write_checksum=True).compress(
            raw
        )
        result = b"QQN1" + struct.pack("<I", len(meta)) + meta + frame
        object.__setattr__(self, "_encoded", result)
        return result

    @classmethod
    def from_bytes(cls, data):
        if len(data) < 8 or data[:4] != b"QQN1":
            raise ValueError("Invalid QQN1 model")
        size = struct.unpack_from("<I", data, 4)[0]
        if not 0 < size <= 65_536 or 8 + size > len(data):
            raise ValueError("Invalid QQN1 metadata length")
        try:
            h = json.loads(data[8 : 8 + size])
            constants = dict(
                version=1,
                profile=Q_PROFILE,
                grid_start=GRID_START,
                grid_step=GRID_STEP,
                grid_size=GRID_SIZE,
                weight_scale=WEIGHT_SCALE,
                activation_scale=255,
                compression="zstd",
            )
            if any(type(h[k]) is not type(v) or h[k] != v for k, v in constants.items()):
                raise ValueError("Unsupported quaternion model profile")
            width = h["width"]
            if type(width) is not int or width not in (4, 8, 16, 32, 64):
                raise ValueError("Unsupported quaternion width")
            q = width // 4
            shapes = ((q, 1, 3, 3), (q, q, 3, 3))
            expected = (
                sum(int(np.prod(shape)) * 4 * 2 + width * 8 for shape in shapes)
                + 3 * width * 2
                + 3 * 8
                + GRID_SIZE * 512 * 4
            )
            if h["raw_bytes"] != expected or zstd.frame_content_size(data[8 + size :]) != expected:
                raise ValueError("QQN1 decompressed size mismatch")
            raw = zstd.ZstdDecompressor().decompress(
                data[8 + size :], max_output_size=expected, allow_extra_data=False
            )
            components, weights, biases, offset = [], [], [], 0
            for shape in shapes:
                count = int(np.prod(shape))
                parts = tuple(
                    np.frombuffer(raw, dtype="<i2", count=count, offset=offset + i * count * 2)
                    .reshape(shape)
                    .astype(np.int16)
                    for i in range(4)
                )
                offset += 4 * count * 2
                components.append(parts)
                weights.append(expand_hamilton(parts))
                biases.append(
                    np.frombuffer(raw, dtype="<i8", count=width, offset=offset).astype(np.int64)
                )
                offset += width * 8
            weights.append(
                np.frombuffer(raw, dtype="<i2", count=3 * width, offset=offset)
                .reshape(3, width, 1, 1)
                .astype(np.int16)
            )
            offset += 3 * width * 2
            biases.append(np.frombuffer(raw, dtype="<i8", count=3, offset=offset).astype(np.int64))
            offset += 3 * 8
            cdfs = np.frombuffer(raw, dtype="<u4", offset=offset).reshape(GRID_SIZE, 512)
            return cls(
                width,
                tuple(weights),
                tuple(biases),
                cdfs,
                h["provenance"],
                bytes(data),
                tuple(components),
            )
        except (KeyError, TypeError, json.JSONDecodeError, zstd.ZstdError) as exc:
            raise ValueError("Malformed QQN1 model") from exc


def export_fixed_qnn(model, provenance):
    components, weights, biases = [], [], []
    for layer in (model.first, model.second):
        parts = []
        for tensor in (layer.r, layer.i, layer.j, layer.k):
            values = np.rint(tensor.detach().cpu().numpy().astype(np.float64) * WEIGHT_SCALE)
            if not np.all(np.isfinite(values)) or np.any(np.abs(values) > 32767):
                raise ValueError("Quaternion weights exceed Q12 int16 range")
            parts.append(values.astype(np.int16))
        components.append(tuple(parts))
        weights.append(expand_hamilton(parts))
        bias = np.rint(layer.bias.detach().cpu().numpy().astype(np.float64) * 255 * WEIGHT_SCALE)
        if not np.all(np.isfinite(bias)) or np.any(bias < -(10**12)) or np.any(bias > 10**12):
            raise ValueError("Quaternion bias exceeds profile bounds")
        biases.append(bias.astype(np.int64))
    head = np.rint(model.head.weight.detach().cpu().numpy().astype(np.float64) * WEIGHT_SCALE)
    bias = np.rint(model.head.bias.detach().cpu().numpy().astype(np.float64) * 255 * WEIGHT_SCALE)
    if not np.all(np.isfinite(head)) or np.any(np.abs(head) > 32767):
        raise ValueError("Quaternion head exceeds Q12 range")
    if not np.all(np.isfinite(bias)) or np.any(bias < -(10**12)) or np.any(bias > 10**12):
        raise ValueError("Quaternion head bias exceeds profile bounds")
    weights.append(head.astype(np.int16))
    biases.append(bias.astype(np.int64))
    return FixedQNN(
        model.width,
        tuple(weights),
        tuple(biases),
        scale_codebook(),
        provenance,
        components=tuple(components),
    )
