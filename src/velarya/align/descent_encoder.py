"""Descent encoder with FiLM altitude/GSD conditioning (TRN §4.4).

The descent encoder maps a live frame into the frozen FM embedding space. FiLM conditions the
features on altitude/GSD so scale is handled explicitly (the alternative — resampling the
reference to the predicted GSD — is exposed as a flag for ablation). Produces dense tokens
(for Head A's geometric stage) and a pooled vector (for coarse retrieval).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from velarya.fm.aggregation import GeM
from velarya.fm.backbone import FMConfig, MarsViT
from velarya.fm.patch_embed import meta_token


class FiLM(nn.Module):
    """Feature-wise linear modulation from a conditioning scalar (altitude or GSD)."""

    def __init__(self, dim: int):
        super().__init__()
        self.to_gamma_beta = nn.Linear(dim, 2 * dim)

    def forward(self, feat: torch.Tensor, cond_value: float) -> torch.Tensor:
        cond = meta_token(cond_value, feat.shape[-1], device=feat.device)
        gamma, beta = self.to_gamma_beta(cond).chunk(2, dim=-1)
        return feat * (1 + gamma) + beta


@dataclass
class DescentEmbedding:
    dense_tokens: torch.Tensor  # (B, N, D)
    pooled: torch.Tensor  # (B, D')


class DescentEncoder(nn.Module):
    """A MarsViT-shaped encoder for descent frames + FiLM conditioning."""

    def __init__(self, cfg: FMConfig, *, film_on: str = "gsd", agg: nn.Module | None = None):
        super().__init__()
        if film_on not in ("gsd", "altitude"):
            raise ValueError("film_on must be 'gsd' or 'altitude'")
        self.cfg = cfg
        self.film_on = film_on
        self.backbone = MarsViT(cfg)
        self.film = FiLM(cfg.dim)
        self.agg = agg if agg is not None else GeM()

    def forward(self, frame: torch.Tensor, *, gsd_m: float, altitude_m: float) -> DescentEmbedding:
        band_ids = torch.zeros(frame.shape[1], dtype=torch.long, device=frame.device)
        out = self.backbone(frame, band_ids, gsd_m)
        cond = gsd_m if self.film_on == "gsd" else altitude_m
        tokens = self.film(out.dense_tokens, cond)
        return DescentEmbedding(dense_tokens=tokens, pooled=self.agg(tokens))
