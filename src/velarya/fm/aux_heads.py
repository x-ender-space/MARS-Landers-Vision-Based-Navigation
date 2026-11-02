"""Auxiliary targets — mineral/thermal as privileged information (TRN §16.8).

The sound way to use mineral/thermal: *predict* them from the image during pretraining,
never feed them in. The encoder learns composition-aware visual features; at inference only
the image is needed, so the runtime stays decoupled from map composition. Losses are masked
where labels are absent (CRISM/OMEGA are sparse) and weighted small (~0.1).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AuxHeads(nn.Module):
    """Tile-level privileged-information heads on the pooled FM feature."""

    def __init__(self, dim: int = 768, n_mineral_classes: int = 12):
        super().__init__()
        self.ti = nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, 1))
        self.min = nn.Sequential(
            nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, n_mineral_classes)
        )

    def loss(
        self,
        feat: torch.Tensor,
        ti_target: torch.Tensor,
        ti_mask: torch.Tensor,
        min_target: torch.Tensor,
        min_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if ti_mask.any():
            l_ti = F.smooth_l1_loss(self.ti(feat).squeeze(-1)[ti_mask], ti_target[ti_mask])
        else:
            l_ti = feat.sum() * 0.0
        if min_mask.any():
            l_min = F.cross_entropy(self.min(feat)[min_mask], min_target[min_mask])
        else:
            l_min = feat.sum() * 0.0
        return l_ti, l_min
