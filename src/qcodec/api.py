"""Public array API for the three exact RGB container families."""

import numpy as np

from .base_reference import MAX_PIXELS
from .hybrid import _rgb, encode_hybrid, decode_hybrid, inspect_hybrid
from .models import load_model, find_model
from .neural_codec import encode_neural, decode_neural, inspect_neural
from .probabilistic import encode_probabilistic, decode_probabilistic, inspect_probabilistic

MAGICS = {b"QHY1": "hybrid", b"QHP1": "table", b"QHN1": "neural"}


def compress_array(pixels, *, method="qnn32", model=None, embed_model=True):
    """Encode nonempty uint8 H×W×3 pixels, preserving every RGB component.

    ``method`` is hybrid, table, cnn32, cnn16 or qnn32. Neural base settings
    are fixed to WHT 8×8 / quality=100, matching the packaged trained models.
    Returned bytes include a model unless embed_model=False is requested.
    """
    pixels = _rgb(pixels)
    if pixels.shape[0] * pixels.shape[1] > MAX_PIXELS:
        raise ValueError(f"Image exceeds the {MAX_PIXELS}-pixel codec limit")
    if method == "hybrid":
        if model is not None or not embed_model:
            raise ValueError("The hybrid method has no model or external-model mode")
        return encode_hybrid(pixels)[0]
    if method not in ("table", "cnn32", "cnn16", "qnn32"):
        raise ValueError(f"Unknown compression method: {method}")
    predictor = load_model(model or method)
    if method == "table":
        from .residual_model import ResidualModel

        if not isinstance(predictor, ResidualModel):
            raise ValueError("Table compression requires a QPM1 table model")
        return encode_probabilistic(pixels, predictor, embed_model=embed_model)[0]
    from .fixed_cnn import FixedCNN

    if not isinstance(predictor, FixedCNN):
        raise ValueError("Neural compression requires a QNC1/QQN1 model")
    expected_kind = "fixed_qnn" if method == "qnn32" else "fixed_cnn"
    expected_width = 16 if method == "cnn16" else 32
    if predictor.model_kind != expected_kind or predictor.width != expected_width:
        raise ValueError(f"The supplied model does not match method {method}")
    return encode_neural(pixels, predictor, embed_model=embed_model)[0]


def inspect_archive(data):
    """Validate stored container extents/hashes and return its metadata.

    This does not execute a network or verify reconstructed pixels. Use
    decompress_array or the verify command for a complete decoding check.
    """
    magic = data[:4]
    if magic not in MAGICS:
        raise ValueError("Unsupported archive: expected QHN1, QHP1 or QHY1")
    inspect = {b"QHN1": inspect_neural, b"QHP1": inspect_probabilistic, b"QHY1": inspect_hybrid}[
        magic
    ]
    header = inspect(data)[0]
    return {
        **header,
        "format": magic.decode("ascii"),
        "archive_bytes": len(data),
        "archive_bpp": 8 * len(data) / (header["height"] * header["width"]),
    }


def decompress_array(data, *, model=None):
    """Decode by magic bytes, checking exact model, contexts and RGB SHA-256."""
    header = inspect_archive(data)
    if header["format"] == "QHY1":
        return decode_hybrid(data)
    predictor = load_model(model) if model is not None else None
    if header["model_storage"] == "external" and predictor is None:
        predictor = find_model(header["model_sha256"])
    decode = decode_neural if header["format"] == "QHN1" else decode_probabilistic
    return decode(data, model=predictor)


def verify_archive(data, *, original=None, model=None):
    pixels = decompress_array(data, model=model)
    if original is not None and not np.array_equal(pixels, original):
        raise ValueError("Decoded RGB pixels differ from the original image")
    return {
        "lossless": True,
        "shape": list(pixels.shape),
        "compared_to_original": original is not None,
    }
