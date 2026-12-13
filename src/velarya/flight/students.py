"""Small flight student networks (TRN §16.14).

Fixed-shape, no data-dependent control flow (so latency is deterministic). These are the
distillation targets for the descent encoder and crater detector/embedder; on the rad-hard
target they are quantized to INT8/fixed-point.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DescentStudent(nn.Module):
    """Compact CNN producing a pooled embedding matching the teacher's embedding dim."""

    def __init__(self, *, out_dim: int = 64, in_ch: int = 1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(64, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x).flatten(1)
        return nn.functional.normalize(self.head(f), dim=-1)


class CraterStudent(nn.Module):
    """Tiny per-pixel crater heatmap head (fixed output size)."""

    def __init__(self, *, in_ch: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x))
