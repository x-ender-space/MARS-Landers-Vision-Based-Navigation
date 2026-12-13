"""MarsViT backbone — ViT over fused tokens, with register tokens.

Register tokens (DINOv2-with-registers, TRN §16.1) absorb high-norm attention artifacts so
the dense feature map stays clean for crater segmentation (Head B). The ``nano`` config is
the laptop test size.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from velarya.fm.patch_embed import CrossBandFusion, FlexiblePatchEmbed, meta_token


@dataclass
class FMConfig:
    dim: int = 768
    depth: int = 12
    heads: int = 12
    patch: int = 16
    max_bands: int = 8
    n_register: int = 4
    fusion_mode: str = "attn"

    @classmethod
    def nano(cls) -> FMConfig:
        """Tiny CPU config for unit tests."""
        return cls(dim=32, depth=2, heads=2, patch=8, max_bands=8, n_register=1)

    @classmethod
    def vit_s(cls) -> FMConfig:
        return cls(dim=384, depth=12, heads=6, patch=16)

    @classmethod
    def vit_b(cls) -> FMConfig:
        return cls(dim=768, depth=12, heads=12, patch=16)


@dataclass
class FMOutput:
    dense_tokens: torch.Tensor  # (B, N, D) spatial patch features
    register_tokens: torch.Tensor  # (B, R, D)


class MarsViT(nn.Module):
    """Patchify -> per-band embed -> cross-band fuse -> +GSD token -> transformer encoder."""

    def __init__(self, cfg: FMConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = FlexiblePatchEmbed(cfg.patch, cfg.dim, cfg.max_bands)
        self.fuse = CrossBandFusion(cfg.dim, cfg.heads, mode=cfg.fusion_mode)
        self.register = nn.Parameter(torch.zeros(1, cfg.n_register, cfg.dim))
        layer = nn.TransformerEncoderLayer(
            cfg.dim, cfg.heads, dim_feedforward=cfg.dim * 4, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.depth)
        nn.init.normal_(self.register, std=0.02)

    def tokenize(self, x: torch.Tensor, band_ids: torch.Tensor, gsd_m: float) -> torch.Tensor:
        """Patch tokens after band-fusion + GSD conditioning, before the transformer.

        Factored out so MAE pretraining masks and encodes the *same* tokens the frozen FM
        sees at inference (no train/inference skew).
        """
        tok = self.fuse(self.embed(x, band_ids))  # (B,N,D)
        return tok + meta_token(gsd_m, tok.shape[-1], device=tok.device)

    def encode_with_registers(self, tok: torch.Tensor) -> torch.Tensor:
        """Prepend register tokens and run the transformer encoder."""
        reg = self.register.expand(tok.shape[0], -1, -1)
        return self.encoder(torch.cat([reg, tok], dim=1))

    def forward(self, x: torch.Tensor, band_ids: torch.Tensor, gsd_m: float) -> FMOutput:
        enc = self.encode_with_registers(self.tokenize(x, band_ids, gsd_m))
        r = self.cfg.n_register
        return FMOutput(dense_tokens=enc[:, r:], register_tokens=enc[:, :r])

    def n_patches(self, hw: int) -> int:
        side = hw // self.cfg.patch
        return side * side
