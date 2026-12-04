"""QHP1: an exact hybrid archive using an explicit histogram probability model.

Supports embedded tables and hash-checked installed models. The same stored
CJ02 bytes can be reused across zstd/global/channel/conditional experiments.
"""

import hashlib
import json
import re
import struct
import time
import numpy as np
from .arithmetic import arithmetic_encode, arithmetic_decode
from .baseline import encode_array
from .base_reference import decode_base, checked_base_header, WHT_PROFILE, FLOAT_PROFILE, MAX_PIXELS
from .datasets import pixel_sha256
from .hybrid import _rgb, compute_residual, restore_pixels
from .residual_model import ResidualModel, residual_symbols, context_indices

MAGIC = b"QHP1"


def _pack(header, base, model_data, residual_data):
    metadata = json.dumps(header, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "ascii"
    )
    return MAGIC + struct.pack(
        "<I", len(metadata)
    ) + metadata + base + model_data + residual_data, 8 + len(metadata)


def encode_probabilistic(
    image,
    model,
    *,
    base_archive=None,
    base_decoder=WHT_PROFILE,
    base_options=None,
    embed_model=True,
):
    started = time.perf_counter()
    image = _rgb(image)
    if not isinstance(model, ResidualModel) or type(embed_model) is not bool:
        raise ValueError("Expected a ResidualModel and boolean model storage flag")
    if base_archive is None:
        options = dict(transform="wht", quality=100, entropy="rle_huffman")
        options.update(base_options or {})
        base_archive, _ = encode_array(image, **options)
    elif base_options is not None:
        raise ValueError("Supply either a stored base or encoder options")
    header_base = checked_base_header(base_archive)
    if image.shape[:2] != (header_base["height"], header_base["width"]):
        raise ValueError("Image/base dimensions mismatch")
    stages = {"base_prepare": time.perf_counter() - started}
    t = time.perf_counter()
    x0 = decode_base(base_archive, base_decoder)
    stages["base_decode"] = time.perf_counter() - t
    t = time.perf_counter()
    residual = compute_residual(image, x0)
    symbols = residual_symbols(residual)
    contexts = context_indices(x0, model.kind)
    stages["residual_context"] = time.perf_counter() - t
    t = time.perf_counter()
    payload, bit_count = arithmetic_encode(symbols, contexts, model.cdfs)
    stages["arithmetic"] = time.perf_counter() - t
    t = time.perf_counter()
    model_data = model.to_bytes()
    stored_model = model_data if embed_model else b""
    h, w = image.shape[:2]
    header = dict(
        version=1,
        height=h,
        width=w,
        channels=3,
        bit_depth=8,
        base_codec="CJ02",
        base_decoder=base_decoder,
        base_bytes=len(base_archive),
        model_storage="embedded" if embed_model else "external",
        model_kind=model.kind,
        model_bytes=len(stored_model),
        model_sha256=hashlib.sha256(model_data).hexdigest(),
        residual_codec="arithmetic32-v1",
        residual_offset=255,
        residual_order="HWC",
        residual_symbols=int(symbols.size),
        residual_bytes=len(payload),
        bit_count=bit_count,
        base_sha256=hashlib.sha256(base_archive).hexdigest(),
        residual_sha256=hashlib.sha256(payload).hexdigest(),
        base_pixel_sha256=pixel_sha256(x0),
        image_pixel_sha256=pixel_sha256(image),
    )
    archive, header_bytes = _pack(header, base_archive, stored_model, payload)
    stages["serialize_and_hash"] = time.perf_counter() - t
    stages["total"] = time.perf_counter() - started
    return archive, dict(
        header=header,
        stages=stages,
        archive_bytes=len(archive),
        header_bytes=header_bytes,
        base_bytes=len(base_archive),
        model_bytes=len(stored_model),
        residual_bytes=len(payload),
    )


def inspect_probabilistic(archive):
    if len(archive) < 8 or archive[:4] != MAGIC:
        raise ValueError("Invalid QHP1 header")
    size = struct.unpack_from("<I", archive, 4)[0]
    if not 0 < size <= 65_536 or 8 + size > len(archive):
        raise ValueError("Invalid probabilistic archive metadata length")
    try:
        header = json.loads(archive[8 : 8 + size])
        constants = dict(
            version=1,
            channels=3,
            bit_depth=8,
            base_codec="CJ02",
            residual_codec="arithmetic32-v1",
            residual_offset=255,
            residual_order="HWC",
        )
        if any(
            header[k] != value or type(header[k]) is not type(value)
            for k, value in constants.items()
        ):
            raise ValueError("Unsupported probabilistic format")
        for key in (
            "height",
            "width",
            "base_bytes",
            "residual_bytes",
            "residual_symbols",
            "bit_count",
        ):
            if type(header[key]) is not int or header[key] < 1:
                raise ValueError("Invalid probabilistic archive dimension or extent")
        h, w = header["height"], header["width"]
        if h * w > MAX_PIXELS or header["residual_symbols"] != 3 * h * w:
            raise ValueError("Wrong residual symbol count")
        if header["bit_count"] < 34 or header["residual_bytes"] != (header["bit_count"] + 7) // 8:
            raise ValueError("Wrong arithmetic byte count")
        if type(header["model_bytes"]) is not int or not 0 <= header["model_bytes"] <= 200_000:
            raise ValueError("Invalid model extent")
        if header["model_storage"] not in ("embedded", "external"):
            raise ValueError("Unknown model storage mode")
        if (header["model_storage"] == "embedded") != (header["model_bytes"] > 0):
            raise ValueError("Model storage/extent mismatch")
        if header["base_decoder"] not in (WHT_PROFILE, FLOAT_PROFILE):
            raise ValueError("Unknown base decoder")
        for key in (
            "base_sha256",
            "model_sha256",
            "residual_sha256",
            "base_pixel_sha256",
            "image_pixel_sha256",
        ):
            if (
                not isinstance(header[key], str)
                or re.fullmatch("[0-9a-f]{64}", header[key]) is None
            ):
                raise ValueError("Invalid probability archive checksum metadata")
        start = 8 + size
        end_base = start + header["base_bytes"]
        end_model = end_base + header["model_bytes"]
        if end_model + header["residual_bytes"] != len(archive):
            raise ValueError("Probability archive extent mismatch or trailing bytes")
        base, model_data, payload = (
            archive[start:end_base],
            archive[end_base:end_model],
            archive[end_model:],
        )
        if hashlib.sha256(base).hexdigest() != header["base_sha256"]:
            raise ValueError("Base checksum mismatch")
        if hashlib.sha256(payload).hexdigest() != header["residual_sha256"]:
            raise ValueError("Arithmetic stream checksum mismatch")
        if model_data and hashlib.sha256(model_data).hexdigest() != header["model_sha256"]:
            raise ValueError("Model checksum mismatch")
        base_header = checked_base_header(base)
        if (base_header["height"], base_header["width"]) != (h, w):
            raise ValueError("Base/archive dimensions mismatch")
        return header, base, model_data, payload
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed probability archive metadata") from exc


def with_external_model(archive):
    """Produce a real external-model archive without re-encoding the symbol stream."""
    header, base, model_data, payload = inspect_probabilistic(archive)
    if not model_data:
        raise ValueError("An embedded model is required for conversion")
    header = {**header, "model_storage": "external", "model_bytes": 0}
    return _pack(header, base, b"", payload)[0]


def decode_probabilistic(archive, *, model=None):
    header, base, model_data, payload = inspect_probabilistic(archive)
    if model_data:
        embedded = ResidualModel.from_bytes(model_data)
        if model is not None and model.sha256 != embedded.sha256:
            raise ValueError("Supplied model differs from embedded model")
        model = embedded
    if model is None:
        raise ValueError("External probability model is required to decode this archive")
    if not isinstance(model, ResidualModel) or model.sha256 != header["model_sha256"]:
        raise ValueError("External model checksum mismatch")
    if model.kind != header["model_kind"]:
        raise ValueError("Model kind mismatch")
    x0 = decode_base(base, header["base_decoder"])
    if pixel_sha256(x0) != header["base_pixel_sha256"]:
        raise ValueError("Base reconstruction drift")
    contexts = context_indices(x0, model.kind)
    symbols = arithmetic_decode(payload, header["bit_count"], contexts, model.cdfs)
    residual = (symbols - 255).astype(np.int16).reshape(x0.shape)
    restored = restore_pixels(x0, residual)
    if pixel_sha256(restored) != header["image_pixel_sha256"]:
        raise ValueError("Restored probability archive image checksum mismatch")
    return restored
