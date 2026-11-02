"""Head A facade: render-and-compare -> metric PoseFix (or None on rejection).

Head A *refines the prior*: the reference is the expected nadir view rendered at the prior
pose, so a zero alignment shift means the live frame matches the prediction (position = prior)
and a nonzero shift is a metric correction. Returns None when the correlation is too weak to
trust — better to stay silent than ship a wrong fix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from velarya.common.frames import FRAME_HASH
from velarya.common.types import PoseFix, StatePrior
from velarya.head_a.pose_cov import assemble_pose_cov, px_to_metric_cov
from velarya.head_a.render_compare import align_coarse_to_fine


@dataclass
class ReferenceView:
    """Expected orbital view rendered at the prior pose, with its metric scale."""

    image: np.ndarray  # (H, W) predicted nadir radiance/intensity
    gsd_m: float


class HeadA:
    def __init__(
        self,
        *,
        min_corr: float = 0.2,
        max_residual: float = 0.5,
        feature_fn=None,
        feat_stride_px: float = 1.0,
        gate_px: float = 30.0,
    ):
        """``feature_fn`` (image -> (Hf,Wf,C) dense features, e.g. the FM/CLAY patch tokens) enables the
        validated v2 coarse->fine path: the feature lock gates the pixel-ZNCC peak (real CTX: 92% <25 m
        vs 83% pixel-only). Without it the result is identical to v1 pixel alignment."""
        self.min_corr = min_corr
        self.max_residual = max_residual
        self.feature_fn = feature_fn
        self.feat_stride_px = feat_stride_px
        self.gate_px = gate_px

    def fix(
        self, live_img: np.ndarray, prior: StatePrior, reference: ReferenceView
    ) -> PoseFix | None:
        live = live_img[0] if live_img.ndim == 3 else live_img
        if self.feature_fn is not None:
            result = align_coarse_to_fine(
                live,
                reference.image,
                live_feat=self.feature_fn(live),
                ref_feat=self.feature_fn(reference.image),
                feat_stride_px=self.feat_stride_px,
                gate_px=self.gate_px,
            )
        else:
            result = align_coarse_to_fine(live, reference.image)

        # confidence gate (a calibrated scalar, never used as sigma)
        confidence = float(np.clip(result.peak_corr, 0.0, 1.0))
        if confidence < self.min_corr or result.residual > self.max_residual:
            return None

        # The reference is rendered at the prior; a feature at world W sits at pixel
        # (W-prior)/gsd in the reference and (W-true)/gsd in the live frame, so the live
        # frame equals the reference shifted by (prior-true)/gsd. align(live, ref) therefore
        # returns (prior-true)/gsd, and the true position is prior MINUS that shift.
        correction_m = result.shift_xy_px * reference.gsd_m
        position = prior.position().copy()
        position[:2] = position[:2] - correction_m

        cov_xy_m = px_to_metric_cov(result.cov_px, reference.gsd_m)
        covariance = assemble_pose_cov(cov_xy_m)

        return PoseFix(
            position_m=position,
            covariance=covariance,
            frame=prior.frame,
            confidence=confidence,
            source="A",
            n_inliers=int(result.peak_corr > 0),
        )

    @staticmethod
    def frame_hash() -> str:
        return FRAME_HASH
