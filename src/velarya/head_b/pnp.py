"""PnP for a downward-looking (nadir) camera + covariance from reprojection geometry.

For a near-nadir descent camera over locally-flat ground at altitude H, a crater at pixel
(u,v) back-projects to world offset ((u-cx)/f * H, (v-cy)/f * H) from the camera's ground
point. So each correspondence gives an estimate of the camera's horizontal position:
    cam_xy = world_xy - ((uv - principal) / f) * H
Position is the least-squares average; covariance comes from the spread/reprojection residual
(geometry, not score) plus the map registration covariance. Requires >=3 correspondences.

The production path uses full EPnP/RANSAC (pycolmap/opencv) with a *fixed* iteration count for
flight determinism; this closed-form nadir solver is the laptop-testable baseline and the
flight variant for the common near-nadir regime.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from velarya.head_a.pose_cov import REGISTRATION_COV_M2
from velarya.head_b.catalog import Correspondence


@dataclass
class PnPResult:
    position_xy_m: np.ndarray  # (2,)
    cov_xy_m: np.ndarray  # (2, 2)
    n_inliers: int
    reproj_rms_m: float


def solve_pnp_nadir(
    corrs: list[Correspondence],
    *,
    focal_px: float,
    principal_pt: tuple[float, float],
    altitude_m: float,
    reg_cov_m2: float = REGISTRATION_COV_M2,
    inlier_tol_m: float = 8.0,
) -> PnPResult | None:
    """Closed-form nadir PnP with deterministic 1-point consensus. None if < 3 inliers.

    Each correspondence votes a camera position; correct matches agree tightly while
    mismatches scatter, so the position with the largest inlier set is robust to >50%
    outliers. This is the fixed-iteration (deterministic) flight RANSAC variant.
    """
    if len(corrs) < 3:
        return None
    cx, cy = principal_pt
    est = []
    for c in corrs:
        u, v = c.image_uv
        off_x = (u - cx) / focal_px * altitude_m
        off_y = (v - cy) / focal_px * altitude_m
        est.append(c.world_xy - np.array([off_x, off_y]))
    est = np.asarray(est)  # (N, 2)

    best_inlier = None
    best_count = -1
    for h in est:  # 1-point hypotheses (deterministic, N iterations)
        inl = np.linalg.norm(est - h, axis=1) <= inlier_tol_m
        c = int(inl.sum())
        if c > best_count:
            best_count, best_inlier = c, inl
    n_in = int(best_inlier.sum())
    if n_in < 3:
        return None  # no consensus -> stay silent

    position = est[best_inlier].mean(axis=0)
    dist = np.linalg.norm(est[best_inlier] - position, axis=1)
    reproj_rms_m = float(np.sqrt(np.mean(dist**2)))
    cov = np.atleast_2d(np.cov(est[best_inlier].T, bias=False)) / n_in
    cov = cov + np.eye(2) * reg_cov_m2
    return PnPResult(
        position_xy_m=position, cov_xy_m=cov, n_inliers=n_in, reproj_rms_m=reproj_rms_m
    )
