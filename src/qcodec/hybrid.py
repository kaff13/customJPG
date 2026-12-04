"""CPU reference: CJ02 base + exact signed RGB residual compressed with zstd.

Lossless concerns RGB uint8 pixels, not original PNG container bytes. No model,
weights, encoder state, or original image is needed to decode the archive.
"""

import hashlib
import json
import re
import struct
import time
import numpy as np
import scipy
import zstandard as zstd
from .baseline import encode_array as encode_base
from .base_reference import decode_base, checked_base_header, WHT_PROFILE, FLOAT_PROFILE, MAX_PIXELS
from .datasets import pixel_sha256

MAGIC = b"QHY1"
RAW_MAGIC = b"QRZ1"
MAX_HEADER = 65_536


def _rgb(pixels):
    pixels = np.asarray(pixels)
    if (
        pixels.dtype != np.uint8
        or pixels.ndim != 3
        or pixels.shape[2] != 3
        or min(pixels.shape[:2]) < 1
        or pixels.shape[0] * pixels.shape[1] > MAX_PIXELS
    ):
        raise ValueError("Expected nonempty RGB uint8 within the decoder pixel limit")
    return pixels


def compute_residual(image, base):
    image, base = _rgb(image), _rgb(base)
    if image.shape != base.shape:
        raise ValueError("Image/base shape mismatch")
    return image.astype(np.int16) - base.astype(np.int16)


def restore_pixels(base, residual):
    base = _rgb(base)
    residual = np.asarray(residual)
    if residual.dtype.kind != "i" or residual.dtype.itemsize != 2 or residual.shape != base.shape:
        raise ValueError("Expected signed int16 residual matching the base")
    if np.any(residual < -255) or np.any(residual > 255):
        raise ValueError("Residual is outside [-255,255]")
    restored = base.astype(np.int32) + residual.astype(np.int32)
    if np.any(restored < 0) or np.any(restored > 255):
        raise ValueError("Residual/base sum is outside RGB uint8; no clipping is allowed")
    return restored.astype(np.uint8)


def _compress(data, level):
    if type(level) is not int or not 1 <= level <= 19:
        raise ValueError("zstd level must be an integer in [1,19]")
    return zstd.ZstdCompressor(
        level=level, threads=0, write_content_size=True, write_checksum=True
    ).compress(data)


def _decompress(frame, expected):
    try:
        # max_output_size alone does not override a frame's declared content size.
        if zstd.frame_content_size(frame) != expected:
            raise ValueError("zstd content size does not match the declared pixel data")
        data = zstd.ZstdDecompressor(max_window_size=MAX_PIXELS * 6 // 1024).decompress(
            frame, max_output_size=expected, allow_extra_data=False
        )
    except zstd.ZstdError as exc:
        raise ValueError("Invalid zstd frame") from exc
    if len(data) != expected:
        raise ValueError("Wrong decompressed data length")
    return data


def _pack(header, *streams):
    metadata = json.dumps(header, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "ascii"
    )
    return MAGIC + struct.pack("<I", len(metadata)) + metadata + b"".join(streams), 8 + len(
        metadata
    )


def encode_hybrid(
    image,
    *,
    transform="wht",
    quality=100,
    block_size=8,
    quant_table=None,
    entropy="rle_huffman",
    zstd_level=3,
):
    started = time.perf_counter()
    image = _rgb(image)
    height, width = image.shape[:2]
    if type(block_size) is not int or block_size not in (4, 8, 16, 32):
        raise ValueError("Supported block sizes: 4, 8, 16, 32")
    if (height + (-height) % block_size) * (width + (-width) % block_size) > MAX_PIXELS:
        raise ValueError("Padded base exceeds the reference decoder limit")
    base, base_info = encode_base(
        image,
        transform=transform,
        quality=quality,
        block_size=block_size,
        quant_table=quant_table,
        entropy=entropy,
    )
    stages = {"base_encode": time.perf_counter() - started}
    profile = WHT_PROFILE if transform == "wht" else FLOAT_PROFILE
    t = time.perf_counter()
    x0 = decode_base(base, profile)  # decode the stored base, not an encoder-side approximation
    stages["base_decode"] = time.perf_counter() - t
    t = time.perf_counter()
    residual = compute_residual(image, x0)
    raw_residual = residual.astype("<i2", copy=False).tobytes(order="C")
    stages["residual"] = time.perf_counter() - t
    t = time.perf_counter()
    frame = _compress(raw_residual, zstd_level)
    stages["zstd"] = time.perf_counter() - t
    t = time.perf_counter()
    header = dict(
        version=1,
        height=height,
        width=width,
        channels=3,
        bit_depth=8,
        base_codec="CJ02",
        base_decoder=profile,
        base_bytes=len(base),
        residual_codec="zstd",
        residual_dtype="<i2",
        residual_order="HWC",
        residual_bytes=len(frame),
        residual_raw_bytes=len(raw_residual),
        zstd_level=zstd_level,
        base_sha256=hashlib.sha256(base).hexdigest(),
        residual_sha256=hashlib.sha256(frame).hexdigest(),
        base_pixel_sha256=pixel_sha256(x0),
        image_pixel_sha256=pixel_sha256(image),
    )
    if profile == FLOAT_PROFILE:
        header["base_encoder_runtime"] = dict(numpy=np.__version__, scipy=scipy.__version__)
    archive, header_bytes = _pack(header, base, frame)
    stages["serialize_and_hash"] = time.perf_counter() - t
    stages["total"] = time.perf_counter() - started
    info = dict(
        header=header,
        stages=stages,
        archive_bytes=len(archive),
        header_bytes=header_bytes,
        base_bytes=len(base),
        residual_bytes=len(frame),
        raw_bytes=image.nbytes,
        base_info=base_info,
        residual_min=int(residual.min()),
        residual_max=int(residual.max()),
    )
    return archive, info


def inspect_hybrid(archive):
    """Validate outer structure and stream hashes, without reconstructing pixels."""
    if len(archive) < 8 or archive[:4] != MAGIC:
        raise ValueError("Invalid QHY1 header")
    size = struct.unpack_from("<I", archive, 4)[0]
    if not 0 < size <= MAX_HEADER or 8 + size > len(archive):
        raise ValueError("Invalid hybrid metadata length")
    try:
        header = json.loads(archive[8 : 8 + size])
        constants = dict(
            version=1,
            channels=3,
            bit_depth=8,
            base_codec="CJ02",
            residual_codec="zstd",
            residual_dtype="<i2",
            residual_order="HWC",
        )
        if any(
            header[k] != value or type(header[k]) is not type(value)
            for k, value in constants.items()
        ):
            raise ValueError("Unsupported hybrid format or version")
        for key in ("height", "width", "base_bytes", "residual_bytes", "residual_raw_bytes"):
            if type(header[key]) is not int or header[key] < 1:
                raise ValueError("Invalid hybrid dimensions or stream extent")
        h, w = header["height"], header["width"]
        if h * w > MAX_PIXELS or header["residual_raw_bytes"] != 6 * h * w:
            raise ValueError("Invalid hybrid pixel or residual count")
        if header["base_decoder"] not in (WHT_PROFILE, FLOAT_PROFILE):
            raise ValueError("Unknown base reconstruction profile")
        if type(header["zstd_level"]) is not int or not 1 <= header["zstd_level"] <= 19:
            raise ValueError("Invalid zstd configuration")
        for key in ("base_sha256", "residual_sha256", "base_pixel_sha256", "image_pixel_sha256"):
            if (
                not isinstance(header[key], str)
                or re.fullmatch("[0-9a-f]{64}", header[key]) is None
            ):
                raise ValueError("Invalid SHA-256 metadata")
        start = 8 + size
        end = start + header["base_bytes"]
        if end + header["residual_bytes"] != len(archive):
            raise ValueError("Hybrid stream extent mismatch or trailing bytes")
        base, frame = archive[start:end], archive[end:]
        if hashlib.sha256(base).hexdigest() != header["base_sha256"]:
            raise ValueError("Embedded base checksum mismatch")
        if hashlib.sha256(frame).hexdigest() != header["residual_sha256"]:
            raise ValueError("Residual stream checksum mismatch")
        base_header = checked_base_header(base)
        if (base_header["height"], base_header["width"]) != (h, w):
            raise ValueError("Embedded base/image dimensions mismatch")
        if header["base_decoder"] == WHT_PROFILE and base_header["transform"] != "wht":
            raise ValueError("Base transform/profile mismatch")
        return header, base, frame
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed hybrid metadata") from exc


def decode_hybrid(archive):
    header, base, frame = inspect_hybrid(archive)
    x0 = decode_base(base, header["base_decoder"])
    if pixel_sha256(x0) != header["base_pixel_sha256"]:
        raise ValueError(
            "Base reconstruction drift: decoder profile/runtime produced different pixels"
        )
    data = _decompress(frame, header["residual_raw_bytes"])
    residual = np.frombuffer(data, dtype="<i2").reshape(header["height"], header["width"], 3)
    restored = restore_pixels(x0, residual)
    if pixel_sha256(restored) != header["image_pixel_sha256"]:
        raise ValueError("Restored image checksum mismatch")
    return restored


def encode_raw_zstd(image, *, zstd_level=3):
    """Self-contained direct-RGB comparator: 44-byte header + one zstd frame."""
    image = _rgb(image)
    h, w = image.shape[:2]
    header = RAW_MAGIC + struct.pack("<II", h, w) + bytes.fromhex(pixel_sha256(image))
    return header + _compress(image.tobytes(order="C"), zstd_level)


def decode_raw_zstd(archive):
    if len(archive) < 44 or archive[:4] != RAW_MAGIC:
        raise ValueError("Invalid raw-zstd reference container")
    h, w = struct.unpack_from("<II", archive, 4)
    if min(h, w) < 1 or h * w > MAX_PIXELS:
        raise ValueError("Invalid raw-zstd dimensions")
    data = _decompress(archive[44:], h * w * 3)
    image = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3).copy()
    if pixel_sha256(image) != archive[12:44].hex():
        raise ValueError("Raw-zstd image checksum mismatch")
    return image
