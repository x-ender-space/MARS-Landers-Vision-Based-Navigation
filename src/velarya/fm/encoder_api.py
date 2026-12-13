"""FMEncoder — the frozen facade the rest of the program imports.

After pretraining the FM is frozen forever (design principle #2). Head A/B and stage-2
alignment consume this facade; they never see the MAE/DINO training wrapper. ``freeze()``
sets eval mode + ``requires_grad_(False)``; a unit test asserts no FM grads flow during
downstream training.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from velarya.common.types import Tile
from velarya.fm.aggregation import GeM
from velarya.fm.backbone import FMConfig, MarsViT


@dataclass
class TileEmbedding:
    dense_tokens: torch.Tensor  # (B, N, D)
    pooled: torch.Tensor  # (B, D')
    gsd_m: float


class FMEncoder(nn.Module):
    def __init__(self, backbone: MarsViT, agg: nn.Module | None = None):
        super().__init__()
        self.backbone = backbone
        self.agg = agg if agg is not None else GeM()
        self._frozen = False

    @classmethod
    def from_config(cls, cfg: FMConfig, agg: nn.Module | None = None) -> FMEncoder:
        return cls(MarsViT(cfg), agg)

    @classmethod
    def from_mae(cls, mae, agg: nn.Module | None = None) -> FMEncoder:
        """Build the inference encoder from a trained MarsMAE (shares the backbone)."""
        return cls(mae.backbone, agg if agg is not None else mae.pool)

    @classmethod
    def from_dino(cls, dino, agg: nn.Module | None = None) -> FMEncoder:
        """Build the inference encoder from a trained MarsDINOv2 (the student backbone)."""
        return cls(dino.backbone, agg if agg is not None else dino.pool)

    def freeze(self) -> FMEncoder:
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self._frozen = True
        return self

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def forward(
        self, x: torch.Tensor, band_ids: torch.Tensor, gsd_m: float
    ) -> TileEmbedding:
        out = self.backbone(x, band_ids, gsd_m)
        pooled = self.agg(out.dense_tokens)
        return TileEmbedding(dense_tokens=out.dense_tokens, pooled=pooled, gsd_m=gsd_m)

    def encode_tile(self, tile: Tile) -> TileEmbedding:
        x = torch.as_tensor(tile.img, dtype=torch.float32).unsqueeze(0)
        band_ids = torch.as_tensor(tile.band_ids, dtype=torch.long)
        ctx = torch.no_grad() if self._frozen else torch.enable_grad()
        with ctx:
            return self.forward(x, band_ids, tile.gsd_m)
