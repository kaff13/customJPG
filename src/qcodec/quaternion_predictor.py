"""Hamilton scale predictor with a CNN-matched entrywise initialization law."""

import math
from torch import nn
from .hamilton import QuaternionConv2d
from .neural_predictor import ScaleCNN


class ScaleQNN(ScaleCNN):
    def __init__(self, width=32):
        nn.Module.__init__(self)
        if width % 4:
            raise ValueError("Quaternion hidden width must be divisible by four")
        self.width = width
        self.first = QuaternionConv2d(1, width // 4)
        self.second = QuaternionConv2d(width // 4, width // 4)
        # Match Conv2d's default uniform +/-1/sqrt(real fan-in), including bias.
        # This controlled experiment does not reuse the probe's wider normal init.
        for layer in (self.first, self.second):
            bound = 1 / math.sqrt(4 * layer.r.shape[1] * 9)
            for weight in (layer.r, layer.i, layer.j, layer.k):
                nn.init.uniform_(weight, -bound, bound)
            nn.init.uniform_(layer.bias, -bound, bound)
        self.head = nn.Conv2d(width, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, math.log(6.0))


def build_predictor(kind, width):
    if kind == "qnn":
        return ScaleQNN(width)
    if kind == "cnn":
        return ScaleCNN(width)
    raise ValueError("Unknown predictor kind")
