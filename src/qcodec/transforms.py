"""Self-contained block transforms compatible with the recorded CJ02 profile.

Only numerical primitives needed by the codec live here. No plotting, dataset
metrics, dynamic imports, or paths to a checkout are required at runtime.
Baseline design: kaff13/customJPG, commit 238faa33352c48fef4f1ad1d4f62700083649377.
"""

from functools import lru_cache

import numpy as np
from scipy.linalg import hadamard

QUANTIZATION_TABLE = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ]
)


def rgb_to_ycbcr(image):
    """Use the frozen float32 input and decimal constants of CJ02."""
    image = image.astype(np.float32)
    red, green, blue = (image[:, :, i] for i in range(3))
    return (
        0.299 * red + 0.587 * green + 0.114 * blue,
        -0.1687 * red - 0.3313 * green + 0.5 * blue + 128,
        0.5 * red - 0.4187 * green - 0.0813 * blue + 128,
    )


def ycbcr_to_rgb(y, cb, cr):
    channels = (
        y + 1.402 * (cr - 128),
        y - 0.34414 * (cb - 128) - 0.71414 * (cr - 128),
        y + 1.772 * (cb - 128),
    )
    return np.clip(np.stack(channels, axis=2), 0, 255).astype(np.uint8)


@lru_cache(maxsize=4)
def zigzag_indices(size):
    """Enumerate alternating anti-diagonals, starting at the DC coefficient."""
    order = []
    for diagonal in range(2 * size - 1):
        cells = [(row, diagonal - row) for row in range(size) if 0 <= diagonal - row < size]
        if diagonal % 2 == 0:
            cells.reverse()
        order.extend(row * size + column for row, column in cells)
    return np.array(order)


class BlockTransform:
    """Numerical adapter used by the CJ02 encoder and reconstruction profiles."""

    def __init__(
        self, block_size=8, quant_table=None, transform=None, itransform=None, quality=100
    ):
        self.block_size = block_size
        self.quality = quality
        self.quant_table = QUANTIZATION_TABLE.copy() if quant_table is None else quant_table
        if transform is None:
            matrix = hadamard(block_size) / np.sqrt(block_size)
            self.transform = lambda block: matrix @ block @ matrix.T
            self.itransform = lambda block: matrix.T @ block @ matrix
        else:
            self.transform = transform
            self.itransform = itransform

    @staticmethod
    def zigzag_scan(block):
        return block.reshape(-1)[zigzag_indices(block.shape[0])]

    @staticmethod
    def zigzag_unscan(values, size):
        block = np.empty(size * size, dtype=values.dtype)
        block[zigzag_indices(size)] = values
        return block.reshape(size, size)

    def reconstruct_channel(self, values, shape, quantization, use_rle=False):
        if use_rle:
            raise ValueError("Entropy decoding must precede block reconstruction")
        size = self.block_size
        output = np.zeros((shape["H2"], shape["W2"]), dtype=np.float32)
        for index, scan in enumerate(values.reshape(-1, size * size)):
            block = self.zigzag_unscan(scan, size).astype(np.float32) * quantization
            row, column = divmod(index, shape["W2"] // size)
            output[row * size : (row + 1) * size, column * size : (column + 1) * size] = (
                self.itransform(block) + 128.0
            )
        return output[: shape["h"], : shape["w"]]


# Compatibility with the small adapter in baseline.py; no upstream module loaded.
JPG = BlockTransform
