"""Integer features shared by CNN training and the standalone CPU decoder."""

import numpy as np
from .hybrid import _rgb


def base_features(base):
    base = _rgb(base).astype(np.int16)
    left = np.pad(base, ((0, 0), (1, 0), (0, 0)), mode="edge")[:, :-1]
    top = np.pad(base, ((1, 0), (0, 0), (0, 0)), mode="edge")[:-1]
    activity = np.maximum(np.abs(base - left), np.abs(base - top)).max(axis=2)
    return 2 * np.concatenate((base, activity[:, :, None]), axis=2) - 255
