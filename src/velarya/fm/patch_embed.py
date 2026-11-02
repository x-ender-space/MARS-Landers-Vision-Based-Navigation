"""Channel-flexible patch embedding + cross-band fusion + metadata conditioning.

Canonical signatures follow TRN §16.7. CTX tiles carry one band (pan); HiRISE tiles carry
pan + DTM-derived channels. One model must accept variable band sets, so each band is
embedded separately with a learned band-type token, then fused across bands by attention
(cheap, since band count C <= 8). The tile is conditioned on GSD (and optionally sun
geometry) via a log-scale sinusoidal token.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class FlexiblePatchEmbed(nn.Module):
    """Per-band patch embed; returns per-band tokens with the band axis preserved.

    The conv is shared across bands; a learned band-type token is added per band so the
    model knows which channel (pan / slope / hillshade / roughness) it is looking at.
    """

    def __init__(self, patch: int = 16, dim: int = 768, max_bands: int = 8):
        super().__init__()
        self.proj = nn.Conv2d(1, dim, kernel_size=patch, stride=patch)
        self.band_embed = nn.Embedding(max_bands, dim)

    def forward(self, x: torch.Tensor, band_ids: torch.Tensor) -> torch.Tensor:
        # x:(B,C,H,W)  band_ids:(C,) -> (B,C,N,dim)
        toks = []
        for c in range(x.shape[1]):
            t = self.proj(x[:, c : c + 1]).flatten(2).transpose(1, 2)  # (B,N,dim)
            toks.append(t + self.band_embed(band_ids[c]))
        return torch.stack(toks, 1)


class CrossBandFusion(nn.Module):
    """Fuse C per-band tokens at each spatial location via attention across bands.

    Default behaviour (TRN §16.7): a learned query attends over the <=8 band tokens at each
    location — cheap, and it preserves the slope/hillshade signal that lets HiRISE
    disambiguate near-identical panchromatic terrain. ``mode="mean"`` is the trivial
    ablation fallback. C=1 (CTX pan) is an exact pass-through in both modes.
    """

    def __init__(self, dim: int = 768, heads: int = 8, mode: str = "attn"):
        super().__init__()
        self.mode = mode
        self.q = nn.Parameter(torch.zeros(1, 1, dim))
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, band_tokens: torch.Tensor) -> torch.Tensor:  # (B,C,N,dim)->(B,N,dim)
        b, c, n, d = band_tokens.shape
        if c == 1:
            return band_tokens[:, 0]  # exact pass-through
        if self.mode == "mean":
            return band_tokens.mean(1)
        x = band_tokens.permute(0, 2, 1, 3).reshape(b * n, c, d)  # (B*N, C, dim)
        fused, _ = self.attn(self.q.expand(b * n, 1, d), x, x)
        return self.norm(fused).reshape(b, n, d)


def meta_token(
    value: float, dim: int = 768, base: float = 1e4, device: str | torch.device = "cpu"
) -> torch.Tensor:
    """Log-scale sinusoidal embedding of a scalar (GSD, sun elevation) -> (dim,)."""
    v = math.log(max(value, 1e-6))
    freqs = torch.exp(torch.arange(0, dim, 2, device=device) * (-math.log(base) / dim))
    ang = v * freqs
    emb = torch.cat([torch.sin(ang), torch.cos(ang)])
    return emb[:dim]
