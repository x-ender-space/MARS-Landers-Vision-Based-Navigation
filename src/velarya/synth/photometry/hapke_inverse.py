"""Tiered albedo inversion (companion spec §3).

Lambert -> Lommel-Seeliger -> full Hapke single-scattering-albedo inversion. The Hapke
inverse exploits monotonicity of reflectance in ``w`` (for fixed geometry) and uses
bracketed bisection per pixel — guaranteed convergence, no derivative blow-up. Grazing and
shadowed pixels carry no albedo information and are returned as NaN.
"""

from __future__ import annotations

import numpy as np

from velarya.synth.photometry.hapke import hapke_reflectance


def albedo_lambert(IF: np.ndarray, mu0: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Quick baseline: albedo ~ I/F / mu0. Masks grazing/shadow to NaN."""
    a = IF / np.clip(mu0, eps, None)
    a = np.where(mu0 < eps, np.nan, a)
    return a


def albedo_lommel_seeliger(
    IF: np.ndarray, mu0: np.ndarray, mu: np.ndarray, eps: float = 1e-3
) -> np.ndarray:
    """Better for dark regolith: I/F = (A/4) * mu0/(mu0+mu); invert for A."""
    denom = mu0 / np.clip(mu0 + mu, eps, None)
    a = 4.0 * IF / np.clip(denom, eps, None)
    a = np.where(mu0 < eps, np.nan, a)
    return a


def invert_hapke_w(
    IF: np.ndarray,
    mu0: np.ndarray,
    mu: np.ndarray,
    phase_deg: float | np.ndarray,
    *,
    xi: float = -0.3,
    B0: float = 1.0,
    h: float = 0.06,
    w_bounds: tuple[float, float] = (1e-3, 0.999),
    mu0_min: float = 1e-2,
    iters: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel single-scattering albedo by vectorized bisection.

    Returns ``(w_map, residual_map)``. Pixels with mu0 < mu0_min (grazing) or non-finite
    I/F are NaN in both. ``residual`` is |rendered(w) - IF| at the solution, used by the
    round-trip gate to threshold inversion quality.
    """
    IF = np.asarray(IF, float)
    valid = np.isfinite(IF) & (mu0 >= mu0_min) & (IF > 0)

    lo = np.full_like(IF, w_bounds[0], dtype=float)
    hi = np.full_like(IF, w_bounds[1], dtype=float)

    def render(w):
        return hapke_reflectance(w, mu0, mu, phase_deg, xi=xi, B0=B0, h=h)

    # monotone increasing in w -> standard bisection on (render(w) - IF)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        f_mid = render(mid) - IF
        too_bright = f_mid > 0
        hi = np.where(too_bright, mid, hi)
        lo = np.where(too_bright, lo, mid)
    w = 0.5 * (lo + hi)
    residual = np.abs(render(w) - IF)

    w = np.where(valid, w, np.nan)
    residual = np.where(valid, residual, np.nan)
    return w, residual
