"""Hapke IMSA forward reflectance — the single source of truth.

Stage A inversion and the Stage B Blender OSL shader must BOTH match this function, so the
invert->re-render round trip is consistent (companion spec §3/§4). Vectorized over arrays so
it runs on whole tiles on the CPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HapkeParams:
    """Regolith BRDF parameters (priors to be calibrated per terrain unit)."""

    w: float = 0.55  # single-scattering albedo
    xi: float = -0.3  # HG phase asymmetry (backscattering regolith)
    B0: float = 1.0  # opposition amplitude (shadow-hiding)
    h: float = 0.06  # opposition width
    theta_bar_deg: float = 20.0  # macroscopic roughness


def henyey_greenstein(cos_g: np.ndarray, xi: float) -> np.ndarray:
    return (1 - xi**2) / (1 + 2 * xi * cos_g + xi**2) ** 1.5


def chandrasekhar_H(x: np.ndarray, w: float | np.ndarray) -> np.ndarray:
    """Approximate Chandrasekhar H-function."""
    g0 = np.sqrt(np.clip(1 - w, 0.0, 1.0))
    return (1 + 2 * x) / (1 + 2 * x * g0)


def hapke_reflectance(
    w: float | np.ndarray,
    mu0: np.ndarray,
    mu: np.ndarray,
    phase_deg: float | np.ndarray,
    *,
    xi: float = -0.3,
    B0: float = 1.0,
    h: float = 0.06,
    eps: float = 1e-3,
) -> np.ndarray:
    """Simplified Hapke reflectance (opposition + multiple scattering).

    ``w`` may be a scalar or a per-pixel albedo map; geometry maps (mu0, mu) are arrays.
    Roughness is handled separately (Stage B shadowing function). Monotone increasing in w
    for fixed geometry, which the inversion relies on.
    """
    g = np.deg2rad(np.asarray(phase_deg, float))
    cosg = np.cos(g)
    P = henyey_greenstein(cosg, xi)
    B = B0 / (1 + (1.0 / h) * np.tan(g / 2))
    Hmu0 = chandrasekhar_H(mu0, w)
    Hmu = chandrasekhar_H(mu, w)
    r = (
        (np.asarray(w, float) / (4 * np.pi))
        * (mu0 / np.clip(mu0 + mu, eps, None))
        * ((1 + B) * P + Hmu0 * Hmu - 1)
    )
    return np.clip(r, 0.0, None)


def hapke_from_params(
    p: HapkeParams, mu0: np.ndarray, mu: np.ndarray, phase_deg: float | np.ndarray
) -> np.ndarray:
    return hapke_reflectance(p.w, mu0, mu, phase_deg, xi=p.xi, B0=p.B0, h=p.h)
