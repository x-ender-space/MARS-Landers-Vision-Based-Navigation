"""Learned crater detector on frozen FM dense tokens (the learned drop-in for ``detect_craters``).

A small convolutional head maps the FM's (H, W, C) dense feature map to a per-cell crater-score
heatmap. It is trained by *distilling* the classical LoG detector (which supplies the target
heatmap), so it learns to read crater structure directly from FM features — no manual labels needed
to bootstrap. Peaks of the predicted heatmap are the detections; the interface matches
``detect_craters`` (returns crater pixel locations + scores).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import maximum_filter


class CraterHead(nn.Module):
    """FM dense features (B, H, W, C) -> crater-score logits (B, H, W)."""

    def __init__(self, in_dim: int = 1024, hidden: int = 256):
        super().__init__()
        self.in_dim = in_dim
        self.net = nn.Sequential(
            nn.Conv2d(in_dim, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(),
            nn.Conv2d(hidden, 1, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # accept (B, H, W, C) or (B, C, H, W)
        if feat.dim() == 4 and feat.shape[-1] == self.in_dim:
            feat = feat.permute(0, 3, 1, 2).contiguous()
        return self.net(feat).squeeze(1)  # (B, H, W) logits


class FineFuseCraterHead(nn.Module):
    """Finer-grid crater detector that breaks the FM patch-grid recall cap.

    ``CraterHead`` is limited to the FM's token grid (e.g. 37x37 for ViT-L/14 @ 518), whose ~14 px
    cells cannot localise small craters — recall caps regardless of feature quality (the cause the
    HiRISE-tier experiment isolated; more data did not help). This head instead *decodes* to a fine
    ``gfine`` x ``gfine`` grid: it upsamples the projected FM features AND fuses a shallow CNN stem on
    the raw image, recovering the high-frequency detail the coarse tokens discard. On HiRISE at a fixed
    6 px tolerance this ~4x'd best-F1 vs ``CraterHead`` (37->148 grid), for ~1 ms extra latency.
    """

    def __init__(self, in_dim: int = 1024, gfine: int = 148):
        super().__init__()
        self.in_dim = in_dim
        self.gfine = gfine
        self.proj = nn.Conv2d(in_dim, 256, 1)
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, 3, padding=1), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.GELU(),
        )
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, 3, 2, 1), nn.GELU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(),
            nn.Conv2d(32, 32, 3, 1, 1), nn.GELU(),
        )
        self.headc = nn.Sequential(
            nn.Conv2d(64 + 32, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 1, 1),
        )

    def forward(self, feat: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
        """feat: (B, H, W, C) or (B, C, H, W) FM tokens; img: (B, 1, Hpx, Wpx) raw grey tile.

        Returns (B, gfine, gfine) crater-score logits at stride ``img_px / gfine``.
        """
        if feat.dim() == 4 and feat.shape[-1] == self.in_dim:
            feat = feat.permute(0, 3, 1, 2).contiguous()
        x = F.interpolate(self.up(self.proj(feat)), size=self.gfine, mode="bilinear",
                          align_corners=False)
        si = F.interpolate(self.stem(img), size=self.gfine, mode="bilinear", align_corners=False)
        return self.headc(torch.cat([x, si], dim=1)).squeeze(1)  # (B, gfine, gfine) logits


def heatmap_target(craters_uv, grid: int, stride_px: float, sigma: float = 1.0) -> np.ndarray:
    """Build a (grid, grid) target heatmap with Gaussian bumps at crater pixel locations."""
    H = np.zeros((grid, grid), np.float32)
    if len(craters_uv) == 0:
        return H
    yy, xx = np.mgrid[0:grid, 0:grid]
    for u, v in craters_uv:
        gx, gy = u / stride_px, v / stride_px
        if 0 <= gx < grid and 0 <= gy < grid:
            H = np.maximum(H, np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * sigma**2)))
    return H


def detect_from_heatmap(heat: np.ndarray, stride_px: float, *, threshold: float = 0.5,
                        max_craters: int = 200):
    """Local-maxima peak extraction from a probability heatmap -> (uv[N,2], scores[N])."""
    mx = maximum_filter(heat, size=3)
    peaks = (heat == mx) & (heat >= threshold)
    ys, xs = np.where(peaks)
    if len(xs) == 0:
        return np.zeros((0, 2)), np.zeros((0,))
    scores = heat[ys, xs]
    order = np.argsort(-scores)[:max_craters]
    uv = np.stack([xs[order] * stride_px, ys[order] * stride_px], axis=1)  # image px (x, y)
    return uv, scores[order]


class PhaseAwareCraterDetector:
    """Altitude-switched crater detector for Head B: classical LoG in the coarse/orbital-scale phase,
    the learned :class:`FineFuseCraterHead` in terminal descent.

    Rationale (both validated end-to-end): at coarse CTX scale (~5 m/px) the LoG detector has high
    Head-B availability and the fine head *starves* PnP (fire 89%->21%/0%); at HiRISE terminal scale
    (~0.25 m/px) the fine head collapses the worst-case error tail (p95 58 m -> 14 m, within-budget
    84%->92%). Switching by altitude gets both: LoG's coarse availability AND the fine head's terminal
    tail reduction. ``log_detect`` and ``fine_detect`` are callables ``(window) -> list[(uv, score)]``;
    the router just picks one by altitude and tags the mode used.
    """

    def __init__(self, switch_alt_m: float, log_detect, fine_detect):
        self.switch_alt_m = switch_alt_m
        self.log_detect = log_detect
        self.fine_detect = fine_detect

    def mode_for(self, altitude_m: float) -> str:
        return "LoG" if altitude_m >= self.switch_alt_m else "fine"

    def __call__(self, window, altitude_m: float):
        """Returns ``(detections, mode)`` where detections is a list of ``(uv, score)``."""
        if altitude_m >= self.switch_alt_m:
            return self.log_detect(window), "LoG"
        return self.fine_detect(window), "fine"
