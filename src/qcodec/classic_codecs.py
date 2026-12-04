"""Lossless RGB comparators with explicit dimensions and real container sizes."""

import gzip
from io import BytesIO
import struct
import zlib
import numpy as np
from PIL import Image
from .base_reference import MAX_PIXELS
from .datasets import pixel_sha256
from .hybrid import _rgb


def encode_gzip(image, level=6):
    image = _rgb(image)
    if type(level) is not int or not 1 <= level <= 9:
        raise ValueError("gzip level must be 1..9")
    h, w = image.shape[:2]
    return (
        b"QGZ1"
        + struct.pack("<II", h, w)
        + bytes.fromhex(pixel_sha256(image))
        + gzip.compress(image.tobytes(order="C"), compresslevel=level, mtime=0)
    )


def decode_gzip(archive):
    if len(archive) < 44 or archive[:4] != b"QGZ1":
        raise ValueError("Invalid RGB gzip container")
    h, w = struct.unpack_from("<II", archive, 4)
    if not min(h, w) or h * w > MAX_PIXELS:
        raise ValueError("Invalid RGB gzip dimensions")
    expected = 3 * h * w
    try:
        decoder = zlib.decompressobj(wbits=31)
        data = decoder.decompress(archive[44:], expected + 1)
        if (
            len(data) != expected
            or not decoder.eof
            or decoder.unused_data
            or decoder.unconsumed_tail
        ):
            raise ValueError("Invalid gzip frame extent or decompressed size")
    except zlib.error as exc:
        raise ValueError("Invalid gzip frame") from exc
    pixels = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3).copy()
    if pixel_sha256(pixels) != archive[12:44].hex():
        raise ValueError("RGB gzip checksum mismatch")
    return pixels


def encode_png(image, level=6):
    image = _rgb(image)
    if type(level) is not int or not 0 <= level <= 9:
        raise ValueError("PNG level must be 0..9")
    stream = BytesIO()
    Image.fromarray(image).save(stream, format="PNG", compress_level=level, optimize=False)
    return stream.getvalue()


def decode_png(archive):
    if (
        len(archive) < 33
        or archive[:8] != b"\x89PNG\r\n\x1a\n"
        or archive[12:16] != b"IHDR"
        or archive[24:26] != bytes([8, 2])
    ):
        raise ValueError("Expected RGB8 PNG header")
    with Image.open(BytesIO(archive)) as image:
        if (
            image.format != "PNG"
            or image.mode != "RGB"
            or min(image.size) < 1
            or image.width * image.height > MAX_PIXELS
        ):
            raise ValueError("Expected RGB8 PNG within pixel limit")
        # Generated comparator files carry no color/EXIF transforms. Pixel values
        # are decoded directly, without convert(), orientation, or ICC processing.
        pixels = np.array(image, dtype=np.uint8)
    return pixels
