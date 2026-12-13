"""Covariance core — pixel alignment covariance -> metric pose covariance + Σ_reg.

The covariance is geometry-derived (from the alignment peak curvature, render_compare) and
then summed with the map registration covariance carried from Phase-0 (TRN §5). A nadir
render-and-compare constrains horizontal position well but altitude weakly, so the z variance
is large (altitude is pinned by the altimeter in the EKF).
"""

from __future__ import annotations

import numpy as np

# Placeholder registration covariance (meters^2), isotropic horizontal. In production this is
# read per map cell from the Phase-0 Σ_reg grid (velarya.registration); set conservatively.
REGISTRATION_COV_M2 = 4.0  # ~2 m 1-sigma


def px_to_metric_cov(cov_px: np.ndarray, gsd_m: float) -> np.ndarray:
    """Convert a 2x2 pixel covariance to a 2x2 metric (meters^2) covariance."""
    s = gsd_m**2
    return cov_px * s


def assemble_pose_cov(
    cov_xy_m: np.ndarray,
    *,
    z_sigma_m: float = 1000.0,
    reg_cov_m2: float = REGISTRATION_COV_M2,
) -> np.ndarray:
    """Build the full 3x3 metric covariance: horizontal from alignment + Σ_reg; z weak."""
    cov = np.zeros((3, 3))
    cov[:2, :2] = cov_xy_m + np.eye(2) * reg_cov_m2
    cov[2, 2] = z_sigma_m**2  # monocular nadir: altitude essentially unconstrained here
    return cov
