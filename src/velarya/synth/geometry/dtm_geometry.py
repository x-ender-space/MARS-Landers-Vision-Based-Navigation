"""Per-pixel geometry from the DTM (companion spec §3).

Surface normals from the DEM gradient (Horn), then per-pixel cosines of incidence (mu0) and
emission (mu) and the phase angle from the sun and view directions. Pure numpy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def surface_normals(dem: np.ndarray, gsd_m: float, method: str = "horn") -> np.ndarray:
    """Unit surface normals (H, W, 3) from a DEM with square pixels of size ``gsd_m``."""
    if method != "horn":
        raise ValueError(f"unknown normal method: {method!r}")
    # Horn's 3x3 gradient
    z = dem.astype(np.float64)
    zp = np.pad(z, 1, mode="edge")
    dzdx = (
        (zp[1:-1, 2:] - zp[1:-1, :-2]) * 2
        + (zp[:-2, 2:] - zp[:-2, :-2])
        + (zp[2:, 2:] - zp[2:, :-2])
    ) / (8.0 * gsd_m)
    dzdy = (
        (zp[2:, 1:-1] - zp[:-2, 1:-1]) * 2
        + (zp[2:, 2:] - zp[:-2, 2:])
        + (zp[2:, :-2] - zp[:-2, :-2])
    ) / (8.0 * gsd_m)
    n = np.stack([-dzdx, -dzdy, np.ones_like(dzdx)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n


@dataclass
class GeomMaps:
    mu0: np.ndarray  # cos(incidence), clipped >= 0
    mu: np.ndarray  # cos(emission), clipped >= 0
    phase_deg: np.ndarray  # phase angle in degrees


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def illum_geometry(
    normals: np.ndarray, sun_dir: np.ndarray, view_dir: np.ndarray
) -> GeomMaps:
    """Compute (mu0, mu, phase) maps for given sun/view directions (world frame)."""
    s = _unit(sun_dir)
    v = _unit(view_dir)
    mu0 = np.clip(normals @ s, 0.0, None)
    mu = np.clip(normals @ v, 0.0, None)
    cos_phase = float(np.clip(s @ v, -1.0, 1.0))
    phase = np.full(mu0.shape, np.degrees(np.arccos(cos_phase)))
    return GeomMaps(mu0=mu0, mu=mu, phase_deg=phase)
