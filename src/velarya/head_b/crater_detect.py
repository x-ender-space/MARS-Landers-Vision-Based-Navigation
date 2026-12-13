"""Crater detection.

Production: a segmentation/keypoint head on frozen FM dense tokens (learned). For a working,
weight-free baseline that is laptop-testable, this provides a classical multi-scale
Laplacian-of-Gaussian blob detector — craters appear as dark-rim/bright-floor (or vice versa)
circular features. The learned detector drops in behind the same ``detect_craters`` contract.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_laplace, maximum_filter


@dataclass
class Crater:
    uv: np.ndarray  # (2,) pixel (x, y)
    radius_px: float
    score: float


def detect_craters(
    img: np.ndarray,
    *,
    min_radius_px: float = 2.0,
    max_radius_px: float = 16.0,
    n_scales: int = 5,
    threshold: float = 0.02,
    max_craters: int = 200,
) -> list[Crater]:
    """Multi-scale LoG blob detection. Returns craters sorted by descending score."""
    g = img[0] if img.ndim == 3 else img
    g = g.astype(np.float64)
    g = (g - g.mean()) / (g.std() + 1e-8)

    sigmas = np.linspace(min_radius_px / np.sqrt(2), max_radius_px / np.sqrt(2), n_scales)
    responses = []
    for s in sigmas:
        # scale-normalized LoG; take abs so both crater polarities respond
        r = np.abs(gaussian_laplace(g, sigma=s) * (s**2))
        responses.append(r)
    stack = np.stack(responses, axis=0)  # (S, H, W)

    # local maxima in (scale, y, x)
    peaks = (stack == maximum_filter(stack, size=(3, 5, 5))) & (stack > threshold)
    si, yi, xi = np.nonzero(peaks)
    craters = [
        Crater(uv=np.array([float(x), float(y)]), radius_px=float(sigmas[s] * np.sqrt(2)),
               score=float(stack[s, y, x]))
        for s, y, x in zip(si, yi, xi, strict=True)
    ]
    craters.sort(key=lambda c: -c.score)
    return craters[:max_craters]
