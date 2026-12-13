"""Residual registration covariance Σ_reg (TRN §5).

jigsaw emits per-point residuals + a bundle covariance; we grid them into a per-region Σ_reg
field keyed to the canonical frame. Every tile's manifest entry references the cell it overlaps,
and the EKF adds Σ_reg to each vision measurement. This is a first-class Phase-0 output, not a
log line — if the map is internally misregistered by 20 m, 20 m is the accuracy floor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from velarya.geodesy.projection import equirectangular_forward


@dataclass
class RegistrationCovariance:
    """Gridded Σ_reg (meters^2) over the map, addressed by cell id."""

    cell_deg: float
    cells: dict[str, np.ndarray]  # cell_id -> 2x2 covariance

    def cell_id(self, lat: float, lon: float) -> str:
        ci = int((lat + 90.0) // self.cell_deg)
        cj = int((lon % 360.0) // self.cell_deg)
        return f"{ci}_{cj}"

    def at(self, lat: float, lon: float, *, default_m2: float = 4.0) -> np.ndarray:
        return self.cells.get(self.cell_id(lat, lon), np.eye(2) * default_m2)


def sigma_reg_grid(
    residual_points: np.ndarray, *, cell_deg: float = 1.0
) -> RegistrationCovariance:
    """Build a Σ_reg grid from jigsaw residual control points.

    ``residual_points`` columns: [lat, lon, res_x_m, res_y_m]. Each cell's covariance is the
    sample covariance of the residual vectors of the control points falling in it.
    """
    pts = np.asarray(residual_points, float)
    grid: dict[str, list] = {}
    tmp = RegistrationCovariance(cell_deg=cell_deg, cells={})
    for lat, lon, rx, ry in pts:
        cid = tmp.cell_id(lat, lon)
        grid.setdefault(cid, []).append([rx, ry])
    cells: dict[str, np.ndarray] = {}
    for cid, res in grid.items():
        arr = np.asarray(res)
        if len(arr) >= 2:
            cells[cid] = np.atleast_2d(np.cov(arr.T, bias=False))
        else:
            cells[cid] = np.eye(2) * float(np.mean(arr**2) if arr.size else 4.0)
    return RegistrationCovariance(cell_deg=cell_deg, cells=cells)


def project_points(latlon: np.ndarray) -> np.ndarray:
    """Project (N,2) lat/lon to (N,2) canonical-frame meters (helper for downstream joins)."""
    return np.array([equirectangular_forward(la, lo) for la, lo in latlon])
