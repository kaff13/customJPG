"""Exact RGB8 image compression with Hadamard bases and CNN/QNN probabilities."""

__version__ = "1.0.0"
from .api import compress_array, decompress_array, inspect_archive, verify_archive

__all__ = ["compress_array", "decompress_array", "inspect_archive", "verify_archive", "__version__"]
