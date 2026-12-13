"""Head A v2 coarse-to-fine: feature lock gates pixel alignment; honest cov inflation on fallback."""
from __future__ import annotations

import numpy as np

from velarya.head_a.render_compare import align_coarse_to_fine, align_translation


def test_no_features_equals_pixel_alignment():
    rng = np.random.default_rng(0)
    img = rng.random((64, 64))
    r = align_coarse_to_fine(img, img)
    p = align_translation(img, img)
    assert np.allclose(r.shift_xy_px, p.shift_xy_px)
    assert np.allclose(r.cov_px, p.cov_px)


def test_features_agree_keeps_precise_pixel_fix():
    rng = np.random.default_rng(1)
    img = rng.random((64, 64))
    feat = rng.random((16, 16, 8))
    # identical features -> feature shift ~0; identical images -> pixel shift ~0 -> they AGREE
    r = align_coarse_to_fine(img, img, live_feat=feat, ref_feat=feat, feat_stride_px=4.0, gate_px=30.0)
    assert np.linalg.norm(r.shift_xy_px) < 1.0
    # agreement -> returns the (tight) pixel covariance unchanged
    assert np.allclose(r.cov_px, align_translation(img, img).cov_px)


def test_features_disagree_falls_back_with_inflated_cov():
    rng = np.random.default_rng(2)
    img = rng.random((64, 64))  # live==ref -> pixel shift ~0
    feat = rng.random((16, 16, 8))
    feat_shifted = np.roll(feat, 5, axis=1)  # feature prior indicates a large x-shift
    stride = 10.0
    r = align_coarse_to_fine(
        img, img, live_feat=feat, ref_feat=feat_shifted, feat_stride_px=stride, gate_px=30.0
    )
    # pixel (~0) disagrees with feature (~50px) beyond the gate -> fall back to the feature estimate
    assert abs(r.shift_xy_px[0]) > 20.0
    # covariance is inflated to ~feature-cell scale (honest degradation, not a confident wrong fix)
    assert r.cov_px[0, 0] >= (stride * 0.7) ** 2 - 1e-6
    assert r.cov_px[0, 0] > align_translation(img, img).cov_px[0, 0]
