"""Tiny synthetic stand-ins so every module is exercisable on a CPU laptop.

No real data, no downloads, no GPU. These generators back the unit-test fixtures and the
``nano`` model configs. Determinism is via an explicit seed (design principle #1).
"""

from __future__ import annotations

import numpy as np

from velarya.common.frames import FRAME_HASH
from velarya.common.types import BBox, DescentFrame, StatePrior, Tile


def rng(seed: int = 1234) -> np.random.Generator:
    return np.random.default_rng(seed)


def synthetic_tile(
    *, bands: int = 1, hw: int = 64, gsd_m: float = 5.0, seed: int = 0
) -> Tile:
    """A tiny multi-band tile with smooth low-frequency structure (not pure noise)."""
    g = rng(seed)
    base = g.normal(size=(bands, hw, hw)).astype(np.float32)
    # low-pass so it looks vaguely terrain-like and matching has something to lock onto
    kernel = np.ones((1, 5, 5), dtype=np.float32) / 25.0
    img = _conv_same(base, kernel)
    return Tile(
        img=img,
        band_ids=np.arange(bands, dtype=np.int64),
        gsd_m=gsd_m,
        bounds=BBox(0.0, 0.0, hw * gsd_m, hw * gsd_m),
        norm_stats=None,
        tile_id=f"SYN_TILE_{seed:06d}",
    )


def synthetic_descent_frame(
    *, hw: int = 64, altitude_m: float = 1000.0, gsd_m: float = 1.0, seed: int = 0
) -> DescentFrame:
    g = rng(seed)
    img = g.normal(size=(1, hw, hw)).astype(np.float32)
    return DescentFrame(
        img=img,
        gsd_m=gsd_m,
        altitude_m=altitude_m,
        intrinsics={"focal_px": float(hw), "principal_pt": (hw / 2, hw / 2)},
        frame_id=f"SYN_FRAME_{seed:06d}",
    )


def synthetic_prior(
    *, position_m=(100.0, 200.0, 1000.0), sigma_m: float = 50.0
) -> StatePrior:
    mean = np.array(list(position_m) + [0.0, 0.0, 0.0], dtype=np.float64)  # pos + vel
    cov = np.diag([sigma_m**2] * 3 + [1.0, 1.0, 1.0]).astype(np.float64)
    return StatePrior(mean=mean, cov=cov)


def synthetic_dtm(*, hw: int = 64, relief_m: float = 50.0, seed: int = 0) -> np.ndarray:
    """A smooth DTM with a couple of bumps — enough to exercise normals/shadows."""
    g = rng(seed)
    yy, xx = np.mgrid[0:hw, 0:hw].astype(np.float32)
    dem = relief_m * (
        np.sin(2 * np.pi * xx / hw) * np.cos(2 * np.pi * yy / hw)
        + 0.3 * g.normal(size=(hw, hw))
    )
    return dem.astype(np.float32)


def frame_hash() -> str:
    return FRAME_HASH


def _conv_same(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Tiny depthwise same-padding box filter (numpy only, no scipy dependency)."""
    c, h, w = x.shape
    pad = k.shape[-1] // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
    out = np.zeros_like(x)
    ks = k.shape[-1]
    for i in range(ks):
        for j in range(ks):
            out += k[0, i, j] * xp[:, i : i + h, j : j + w]
    return out
