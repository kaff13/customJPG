"""Versioned reconstruction profiles for a base embedded in a lossless archive.

CJ02 itself is unchanged. The integer WHT profile specifies exact rounding;
the legacy floating profile requires a stored pixel hash to detect drift.
"""

import json
import struct
import numpy as np
from .baseline import read_coefficients, decode_array

WHT_PROFILE = "wht-rational-v1"
FLOAT_PROFILE = "cj02-float-v1"
MAX_PIXELS = 16_777_216


def checked_base_header(archive):
    if len(archive) < 8 or archive[:4] != b"CJ02":
        raise ValueError("Invalid embedded CJ02 base")
    size = struct.unpack_from("<I", archive, 4)[0]
    if not 0 < size <= 1_000_000 or 8 + size > len(archive):
        raise ValueError("Invalid base metadata length")
    try:
        header = json.loads(archive[8 : 8 + size])
        h, w, n = (header[k] for k in ("height", "width", "block_size"))
        if any(type(v) is not int or v < 1 for v in (h, w, n)):
            raise ValueError("Invalid base dimensions")
        if n not in (4, 8, 16, 32) or (h + (-h) % n) * (w + (-w) % n) > MAX_PIXELS:
            raise ValueError("Base dimensions exceed the reference decoder limit")
        streams = header["streams"]
        if not isinstance(streams, list) or len(streams) != 3:
            raise ValueError("Expected three base streams")
        for item in streams:
            if any(type(item[k]) is not int or item[k] < 0 for k in ("bytes", "count")):
                raise ValueError("Invalid base stream extent")
        return header
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed base metadata") from exc


def hadamard_integer(n):
    matrix = np.ones((1, 1), dtype=np.int64)
    while matrix.shape[0] < n:
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    return matrix


def decode_wht_rational(archive):
    """Integer/rational inverse WHT and RGB conversion, then floor and clip.

    For H with entries +/-1, the normalized 2D inverse is H.T @ C @ H / n.
    Quantization is exactly table*100/quality. All three channel numerators
    have denominator n*quality. Decimal color constants are exact rationals.
    This is deliberately a separate profile from legacy float32 reconstruction.
    """
    checked_base_header(archive)
    header, jpg, arrays = read_coefficients(archive)
    if header["transform"] != "wht":
        raise ValueError("The rational WHT profile requires a WHT base")
    h, w, n = (header[k] for k in ("height", "width", "block_size"))
    ph, pw = h + (-h) % n, w + (-w) % n
    denominator = n * header["quality"]
    table = np.asarray(header["quant_table"], dtype=np.int64)
    matrix = hadamard_integer(n)
    scan = jpg.zigzag_scan(np.arange(n * n).reshape(n, n))
    channels = []
    for values in arrays:
        blocks = np.empty((values.size // (n * n), n * n), dtype=np.int64)
        blocks[:, scan] = values.reshape(-1, n * n)
        weighted = blocks.reshape(-1, n, n) * table
        # A Python-int bound is checked before performing int64 arithmetic.
        bound = 100 * n * n * int(np.max(np.abs(weighted))) + 128 * denominator
        if bound * 102_914 > np.iinfo(np.int64).max:
            raise ValueError("Base exceeds safe int64 reconstruction bounds")
        numerators = 100 * (matrix.T @ weighted @ matrix) + 128 * denominator
        plane = numerators.reshape(ph // n, pw // n, n, n).transpose(0, 2, 1, 3).reshape(ph, pw)
        channels.append(plane[:h, :w])
    y, cb, cr = channels
    cb = cb - 128 * denominator
    cr = cr - 128 * denominator
    red = (500 * y + 701 * cr) // (500 * denominator)
    green = (50_000 * y - 17_207 * cb - 35_707 * cr) // (50_000 * denominator)
    blue = (250 * y + 443 * cb) // (250 * denominator)
    return np.clip(np.stack((red, green, blue), axis=-1), 0, 255).astype(np.uint8)


def decode_base(archive, profile):
    checked_base_header(archive)
    if profile == WHT_PROFILE:
        return decode_wht_rational(archive)
    if profile == FLOAT_PROFILE:
        return decode_array(archive)
    raise ValueError("Unknown base reconstruction profile")
