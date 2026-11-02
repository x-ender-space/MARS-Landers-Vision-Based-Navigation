"""Head B facade: detect -> match -> PnP -> metric PoseFix (or None).

Returns None when fewer than 3 craters match or the reprojection is too loose — Head B is
expected to be silent in crater-free terrain, and the gate treats that as valid (just
single-head / lower confidence), never a wrong fix.
"""

from __future__ import annotations

import numpy as np

from velarya.common.types import PoseFix, StatePrior
from velarya.head_a.pose_cov import assemble_pose_cov
from velarya.head_b.catalog import CraterCatalog
from velarya.head_b.crater_detect import detect_craters
from velarya.head_b.pnp import solve_pnp_nadir


class HeadB:
    def __init__(
        self,
        *,
        gate_radius_m: float = 500.0,
        max_reproj_rms_m: float = 50.0,
        detect_threshold: float = 0.02,
        detect_max: int = 200,
    ):
        self.gate_radius_m = gate_radius_m
        self.max_reproj_rms_m = max_reproj_rms_m
        self.detect_threshold = detect_threshold
        self.detect_max = detect_max

    def fix(
        self,
        live_img: np.ndarray,
        prior: StatePrior,
        catalog: CraterCatalog,
        *,
        focal_px: float,
        principal_pt: tuple[float, float],
    ) -> PoseFix | None:
        craters = detect_craters(
            live_img, threshold=self.detect_threshold, max_craters=self.detect_max
        )
        if len(craters) < 3:
            return None

        det_uv = np.array([c.uv for c in craters])
        alt = float(prior.position()[2])
        cx, cy = principal_pt
        # approximate world coords of detections from the prior (for descriptor matching)
        det_world = prior.position()[:2] + (det_uv - np.array([cx, cy])) / focal_px * alt

        gate = catalog.gated_subset(prior.position()[:2], self.gate_radius_m)
        corrs = catalog.match(det_uv, det_world, gate)
        result = solve_pnp_nadir(
            corrs, focal_px=focal_px, principal_pt=principal_pt, altitude_m=alt
        )
        if result is None or result.reproj_rms_m > self.max_reproj_rms_m:
            return None

        position = prior.position().copy()
        position[:2] = result.position_xy_m
        covariance = assemble_pose_cov(result.cov_xy_m, reg_cov_m2=0.0)  # Σ_reg already in PnP

        confidence = float(np.clip(result.n_inliers / 10.0, 0.0, 1.0))
        return PoseFix(
            position_m=position,
            covariance=covariance,
            frame=prior.frame,
            confidence=confidence,
            source="B",
            n_inliers=result.n_inliers,
        )
