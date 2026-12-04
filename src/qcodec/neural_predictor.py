"""Small real CNN predicting a discretized Laplace scale from the known base."""

import math
import torch
from torch import nn


class ScaleCNN(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.width = width
        self.first = nn.Conv2d(4, width, 3, padding=1)
        self.second = nn.Conv2d(width, width, 3, padding=1)
        self.head = nn.Conv2d(width, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, math.log(6.0))

    def forward(self, x):
        return self.head(torch.relu(self.second(torch.relu(self.first(x)))))


def laplace_nll_bits(log_scale, residual):
    """Mean=1/2, stable bin integrals, tails folded into the two endpoints."""
    log_scale = torch.clamp(log_scale, -177 / 255, 1083 / 255)
    inverse = torch.exp(-log_scale)
    distance = torch.abs(residual - 0.5) - 0.5
    logp = -math.log(2) - distance * inverse + torch.log(-torch.expm1(-inverse))
    logp = torch.where(residual == -255, -math.log(2) - 255 * inverse, logp)
    logp = torch.where(residual == 255, -math.log(2) - 254 * inverse, logp)
    return -logp / math.log(2)
