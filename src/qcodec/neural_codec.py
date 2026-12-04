"""QHN1: exact CNN/QNN contexts + the existing arithmetic32-v1 residual coder."""

import hashlib
import json
import re
import struct
import time
import numpy as np
from .arithmetic import arithmetic_encode, arithmetic_decode
from .baseline import encode_array
from .base_reference import decode_base, WHT_PROFILE, checked_base_header
from .datasets import pixel_sha256
from .hybrid import _rgb, compute_residual, restore_pixels
from .probabilistic import inspect_probabilistic
from .residual_model import residual_symbols
from .fixed_cnn import FixedCNN, PROFILE, load_neural_model
from .fixed_qnn import Q_PROFILE


def _pack(header, base, model_data, payload):
    metadata = json.dumps(header, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "ascii"
    )
    return b"QHN1" + struct.pack(
        "<I", len(metadata)
    ) + metadata + base + model_data + payload, 8 + len(metadata)


def encode_neural(image, model, *, base_archive=None, embed_model=True, return_contexts=False):
    started = time.perf_counter()
    image = _rgb(image)
    if not isinstance(model, FixedCNN) or type(embed_model) is not bool:
        raise ValueError("Expected a fixed-point neural model and boolean storage flag")
    if base_archive is None:
        base_archive, _ = encode_array(image, transform="wht", quality=100, entropy="rle_huffman")
    bh = checked_base_header(base_archive)
    if image.shape[:2] != (bh["height"], bh["width"]):
        raise ValueError("Image/base dimensions differ")
    x0 = decode_base(base_archive, WHT_PROFILE)
    residual = compute_residual(image, x0)
    stages = {"base_prepare_decode": time.perf_counter() - started}
    t = time.perf_counter()
    contexts = model.predict(x0)
    stages["fixed_cnn"] = time.perf_counter() - t
    t = time.perf_counter()
    payload, bit_count = arithmetic_encode(residual_symbols(residual), contexts, model.cdfs)
    stages["arithmetic"] = time.perf_counter() - t
    t = time.perf_counter()
    model_data = model.to_bytes()
    stored = model_data if embed_model else b""
    h, w = image.shape[:2]
    header = dict(
        version=1,
        height=h,
        width=w,
        channels=3,
        bit_depth=8,
        base_codec="CJ02",
        base_decoder=WHT_PROFILE,
        base_bytes=len(base_archive),
        model_kind=model.model_kind,
        neural_profile=model.profile,
        model_storage="embedded" if embed_model else "external",
        model_bytes=len(stored),
        model_sha256=hashlib.sha256(model_data).hexdigest(),
        residual_codec="arithmetic32-v1",
        residual_offset=255,
        residual_order="HWC",
        residual_symbols=int(image.size),
        residual_bytes=len(payload),
        bit_count=bit_count,
        context_sha256=hashlib.sha256(contexts.tobytes()).hexdigest(),
        base_sha256=hashlib.sha256(base_archive).hexdigest(),
        residual_sha256=hashlib.sha256(payload).hexdigest(),
        base_pixel_sha256=pixel_sha256(x0),
        image_pixel_sha256=pixel_sha256(image),
    )
    archive, header_bytes = _pack(header, base_archive, stored, payload)
    stages["serialize_and_hash"] = time.perf_counter() - t
    stages["total"] = time.perf_counter() - started
    info = dict(
        header=header,
        stages=stages,
        archive_bytes=len(archive),
        header_bytes=header_bytes,
        base_bytes=len(base_archive),
        model_bytes=len(stored),
        residual_bytes=len(payload),
    )
    if return_contexts:
        info["contexts"] = contexts
    return archive, info


def inspect_neural(archive):
    if len(archive) < 8 or archive[:4] != b"QHN1":
        raise ValueError("Invalid QHN1 neural archive")
    # QHN1 shares QHP1's validated envelope but has a different model and context profile.
    header, base, model_data, payload = inspect_probabilistic(b"QHP1" + archive[4:])
    if (header.get("neural_profile"), header["model_kind"]) not in (
        (PROFILE, "fixed_cnn"),
        (Q_PROFILE, "fixed_qnn"),
    ):
        raise ValueError("Unknown neural archive profile")
    if header["base_decoder"] != WHT_PROFILE:
        raise ValueError("The fixed neural profile requires an integer WHT base")
    digest = header.get("context_sha256")
    if not isinstance(digest, str) or re.fullmatch("[0-9a-f]{64}", digest) is None:
        raise ValueError("Invalid neural context fingerprint")
    return header, base, model_data, payload


def external_neural_archive(archive):
    header, base, model_data, payload = inspect_neural(archive)
    if not model_data:
        raise ValueError("Expected an embedded model")
    return _pack({**header, "model_storage": "external", "model_bytes": 0}, base, b"", payload)[0]


def decode_neural(archive, *, model=None, return_info=False):
    started = time.perf_counter()
    header, base, stored, payload = inspect_neural(archive)
    if stored:
        embedded = load_neural_model(stored)
        if model is not None and model.sha256 != embedded.sha256:
            raise ValueError("Supplied neural model differs from embedded model")
        model = embedded
    if model is None:
        raise ValueError("External neural model is required")
    if not isinstance(model, FixedCNN) or model.sha256 != header["model_sha256"]:
        raise ValueError("Neural model checksum mismatch")
    if (model.profile, model.model_kind) != (header["neural_profile"], header["model_kind"]):
        raise ValueError("Neural model/archive profile mismatch")
    stages = {"parse_and_model": time.perf_counter() - started}
    t = time.perf_counter()
    x0 = decode_base(base, WHT_PROFILE)
    if pixel_sha256(x0) != header["base_pixel_sha256"]:
        raise ValueError("Base reconstruction drift")
    stages["base_decode_and_verify"] = time.perf_counter() - t
    t = time.perf_counter()
    contexts = model.predict(x0)
    if hashlib.sha256(contexts.tobytes()).hexdigest() != header["context_sha256"]:
        raise ValueError("Neural integer context mismatch")
    stages["context_prediction_and_verify"] = time.perf_counter() - t
    t = time.perf_counter()
    symbols = arithmetic_decode(payload, header["bit_count"], contexts, model.cdfs)
    stages["arithmetic"] = time.perf_counter() - t
    t = time.perf_counter()
    restored = restore_pixels(x0, (symbols - 255).astype(np.int16).reshape(x0.shape))
    if pixel_sha256(restored) != header["image_pixel_sha256"]:
        raise ValueError("Neural archive RGB checksum mismatch")
    stages["restore_and_verify"] = time.perf_counter() - t
    stages["total"] = time.perf_counter() - started
    return (restored, dict(stages=stages)) if return_info else restored
