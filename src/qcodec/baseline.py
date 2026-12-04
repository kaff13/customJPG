"""CJ02: a self-describing *lossy base* codec with interchangeable entropy.

Pixel transforms and quantization follow the frozen customJPG implementation.
An entropy round trip is exact; an image round trip generally is not.
"""

import json
import struct
import time
import zlib
import numpy as np
from scipy.fftpack import dct, idct
from .entropy import encode_coefficients, decode_coefficients

from . import transforms as legacy


def dct_transform(block):
    return dct(dct(block.T, norm="ortho").T, norm="ortho")


def idct_transform(block):
    return idct(idct(block.T, norm="ortho").T, norm="ortho")


def make_legacy(transform="wht", block_size=8, quality=100, quant_table=None):
    if transform not in {"wht", "dct"}:
        raise ValueError("Unknown transform")
    if block_size not in {4, 8, 16, 32}:
        raise ValueError("Supported block sizes: 4, 8, 16, 32")
    if not isinstance(quality, (int, np.integer)) or not 1 <= quality <= 255:
        raise ValueError("quality must be an integer in [1,255]")
    if quant_table is None and block_size != 8:
        raise ValueError("An explicit quantization table is required outside 8x8")
    if quant_table is not None:
        quant_table = np.asarray(quant_table)
        if quant_table.shape != (block_size, block_size) or not np.all(np.isfinite(quant_table)):
            raise ValueError("Wrong quantization table shape or values")
        if (
            np.any(quant_table < 1)
            or np.any(quant_table > 32767)
            or np.any(quant_table != np.round(quant_table))
        ):
            raise ValueError("Quantization entries must be positive int16 integers")
    args = dict(block_size=block_size, quality=quality, quant_table=quant_table)
    if transform == "dct":
        args.update(transform=dct_transform, itransform=idct_transform)
    return legacy.JPG(**args)


def encode_array(
    image, *, transform="wht", quality=100, block_size=8, quant_table=None, entropy="rle"
):
    started = time.perf_counter()
    image = np.asarray(image)
    if (
        image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 1
    ):
        raise ValueError("Expected a nonempty uint8 RGB array")
    jpg = make_legacy(transform, block_size, quality, quant_table)
    channels = legacy.rgb_to_ycbcr(image)
    stage = {"color": time.perf_counter() - started}
    height, width = image.shape[:2]
    ph, pw = (-height) % block_size, (-width) % block_size
    q = jpg.quant_table * (100.0 / quality)
    coefficient_arrays = []
    transform_s = quant_s = zigzag_s = 0.0
    prepare_started = time.perf_counter()
    for channel in channels:
        padded = np.pad(channel, ((0, ph), (0, pw)), mode="edge").astype(np.float32)
        blocks = []
        for y in range(0, height + ph, block_size):
            for x in range(0, width + pw, block_size):
                block = padded[y : y + block_size, x : x + block_size] - 128.0
                t = time.perf_counter()
                coeff = jpg.transform(block)
                transform_s += time.perf_counter() - t
                t = time.perf_counter()
                quantized = np.round(coeff / q).astype(np.int16)
                quant_s += time.perf_counter() - t
                t = time.perf_counter()
                blocks.append(jpg.zigzag_scan(quantized))
                zigzag_s += time.perf_counter() - t
        coefficient_arrays.append(np.concatenate(blocks))
    stage["coefficient_pipeline"] = time.perf_counter() - prepare_started
    stage.update(transform=transform_s, quantization=quant_s, zigzag=zigzag_s)
    t = time.perf_counter()
    streams = []
    stream_info = []
    for values in coefficient_arrays:
        actual_method, payload = encode_coefficients(values, entropy)
        streams.append(payload)
        stream_info.append(
            dict(
                method=actual_method,
                count=int(values.size),
                bytes=len(payload),
                coefficient_crc32=zlib.crc32(values.astype("<i2").tobytes()),
            )
        )
    stage["entropy"] = time.perf_counter() - t
    header = dict(
        version=2,
        height=height,
        width=width,
        block_size=block_size,
        quality=quality,
        transform=transform,
        quant_table=jpg.quant_table.astype(int).tolist(),
        streams=stream_info,
    )
    t = time.perf_counter()
    metadata = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("ascii")
    archive = b"CJ02" + struct.pack("<I", len(metadata)) + metadata + b"".join(streams)
    stage["serialize"] = time.perf_counter() - t
    stage["total"] = time.perf_counter() - started
    # Nested operation timings add overhead: report separately from clean end-to-end runs.
    return archive, dict(
        header=header,
        stages=stage,
        header_bytes=8 + len(metadata),
        payload_bytes=sum(map(len, streams)),
    )


def read_coefficients(archive):
    if len(archive) < 8 or archive[:4] != b"CJ02":
        raise ValueError("Invalid CJ02 header")
    size = struct.unpack_from("<I", archive, 4)[0]
    if size > 1_000_000 or 8 + size > len(archive):
        raise ValueError("Invalid metadata length")
    header = json.loads(archive[8 : 8 + size])
    if header["version"] != 2 or len(header["streams"]) != 3:
        raise ValueError("Unsupported archive")
    n = header["block_size"]
    jpg = make_legacy(header["transform"], n, header["quality"], header["quant_table"])
    h, w = header["height"], header["width"]
    if not isinstance(h, int) or not isinstance(w, int) or min(h, w) <= 0:
        raise ValueError("Invalid dimensions")
    expected = ((h + n - 1) // n) * ((w + n - 1) // n) * n * n
    offset = 8 + size
    arrays = []
    for info in header["streams"]:
        if info["count"] != expected or info["bytes"] < 0 or offset + info["bytes"] > len(archive):
            raise ValueError("Invalid stream extent")
        payload = archive[offset : offset + info["bytes"]]
        values = decode_coefficients(payload, info["method"], expected)
        if zlib.crc32(values.astype("<i2").tobytes()) != info["coefficient_crc32"]:
            raise ValueError("Coefficient checksum mismatch")
        arrays.append(values)
        offset += info["bytes"]
    if offset != len(archive):
        raise ValueError("Trailing archive bytes")
    return header, jpg, arrays


def decode_array(archive):
    header, jpg, arrays = read_coefficients(archive)
    h, w, n = header["height"], header["width"], header["block_size"]
    info = dict(h=h, w=w, H2=h + (-h) % n, W2=w + (-w) % n, num_blocks=arrays[0].size // (n * n))
    q = jpg.quant_table * (100.0 / header["quality"])
    channels = [jpg.reconstruct_channel(values, info, q, False) for values in arrays]
    return legacy.ycbcr_to_rgb(*channels)
