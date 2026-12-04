"""Hamilton convolution shared by the trained QNN implementation."""

import math
import torch
from torch import nn
from torch.nn import functional as F


class QuaternionConv2d(nn.Module):
    """Left Hamilton product, channels ordered [real, i, j, k]."""

    def __init__(self, in_q, out_q, kernel_size=3):
        super().__init__()
        self.padding = kernel_size // 2
        shape = (out_q, in_q, kernel_size, kernel_size)
        self.r = nn.Parameter(torch.empty(shape))
        self.i = nn.Parameter(torch.empty(shape))
        self.j = nn.Parameter(torch.empty(shape))
        self.k = nn.Parameter(torch.empty(shape))
        self.bias = nn.Parameter(torch.zeros(4 * out_q))
        for weight in [self.r, self.i, self.j, self.k]:
            nn.init.normal_(weight, std=1 / math.sqrt(4 * in_q * kernel_size**2))

    def expanded_weight(self):
        r, i, j, k = (self.r, self.i, self.j, self.k)
        return torch.cat(
            [
                torch.cat([r, -i, -j, -k], 1),
                torch.cat([i, r, -k, j], 1),
                torch.cat([j, k, r, -i], 1),
                torch.cat([k, -j, i, r], 1),
            ],
            0,
        )

    def forward(self, x):
        return F.conv2d(x, self.expanded_weight(), self.bias, padding=self.padding)
