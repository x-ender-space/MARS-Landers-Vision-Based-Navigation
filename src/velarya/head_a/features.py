"""Appearance-robust dense channels for cross-source (real descent frame ↔ orbital ortho) alignment.

Real descent frames and the orbital ortho differ in sensor response, exposure, haze and (partly) sun
direction, so raw intensity is a poor alignment signal. Local contrast normalisation removes
per-region gain/offset; the gradient-orientation channels encode edge structure independently of
contrast magnitude. Any (C,H,W) extractor works with the aligner — FM dense features (PixLoc-style
feature-metric alignment) plug in through the same signature.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.ndimage import gaussian_filter

FeatureFn = Callable[[np.ndarray], np.ndarray]


def _fill_nan(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(img)
    if valid.all():
        return img.astype(np.float64), valid
    fill = float(np.nanmean(img)) if valid.any() else 0.0
    return np.where(valid, img, fill).astype(np.float64), valid


def lcn(img: np.ndarray, sigma: float = 6.0, eps: float = 1e-3) -> np.ndarray:
    """Local contrast normalisation: (I - μ_local) / σ_local. NaNs (no-data) are handled by masking."""
    a, valid = _fill_nan(img)
    w = valid.astype(np.float64)
    ws = gaussian_filter(w, sigma) + 1e-9
    mu = gaussian_filter(a * w, sigma) / ws
    var = gaussian_filter((a - mu) ** 2 * w, sigma) / ws
    out = (a - mu) / np.sqrt(var + eps * (np.nanstd(a) ** 2 + 1e-12))
    out[~valid] = 0.0
    return out


def lcn_features(img: np.ndarray, sigma: float = 6.0, pre_blur: float = 1.0) -> np.ndarray:
    """1-channel LCN (after a light blur that suppresses sensor noise / aliasing)."""
    a, valid = _fill_nan(img)
    if pre_blur > 0:
        a = gaussian_filter(a, pre_blur)
    a[~valid] = np.nan
    return lcn(a, sigma)[None]


def gradient_features(img: np.ndarray, sigma: float = 6.0, pre_blur: float = 1.0) -> np.ndarray:
    """LCN + doubled-angle gradient orientation (cos2θ, sin2θ)·m̂ — 3 channels.

    Doubling the angle makes the channel invariant to contrast *polarity* (a ridge lit from the other
    side flips the gradient sign but not its orientation), which is the dominant real-vs-ortho change.
    """
    base = lcn_features(img, sigma, pre_blur)[0]
    gy, gx = np.gradient(gaussian_filter(base, 1.0))
    m = np.hypot(gx, gy)
    mn = m / (gaussian_filter(m, sigma) + 1e-6)
    th = np.arctan2(gy, gx)
    return np.stack([base, np.cos(2 * th) * np.tanh(mn), np.sin(2 * th) * np.tanh(mn)])


FEATURES: dict[str, FeatureFn] = {"lcn": lcn_features, "grad": gradient_features}
