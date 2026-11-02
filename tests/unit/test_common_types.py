from __future__ import annotations

import numpy as np

from velarya.common import testing as T
from velarya.common.norm import BandStats, compute_band_stats, normalize
from velarya.common.types import PoseFix


def test_synthetic_tile_shapes():
    t = T.synthetic_tile(bands=3, hw=32, seed=0)
    assert t.img.shape == (3, 32, 32)
    assert t.band_ids.tolist() == [0, 1, 2]
    assert t.bounds is not None


def test_state_prior_ellipse_and_gsd():
    p = T.synthetic_prior(position_m=(0.0, 0.0, 2000.0), sigma_m=30.0)
    assert p.ellipse_radius_m(3.0) == 90.0  # 3 * 30
    # altitude 2000 m, focal 1000 px -> 2 m/px
    assert p.expected_gsd(focal_px=1000.0, frame_height_px=1024) == 2.0


def test_band_stats_roundtrip_and_normalize():
    g = T.rng(0)
    vals = g.normal(loc=5.0, scale=2.0, size=10000).astype(np.float32)
    stats = compute_band_stats(vals)
    assert abs(stats.median - 5.0) < 0.2
    d = stats.to_dict()
    assert BandStats.from_dict(d) == stats
    out = normalize(vals, stats, method="mad")
    assert abs(float(np.median(out))) < 0.05  # centered


def test_normalize_preserves_nan():
    stats = BandStats(0.0, 1.0, -1.0, 1.0)
    arr = np.array([0.0, np.nan, 1.0], dtype=np.float32)
    out = normalize(arr, stats, method="mad")
    assert np.isnan(out[1])


def test_posefix_covariance_is_separate_from_confidence():
    # The contract: covariance is metric geometry; confidence is a separate scalar.
    fix = PoseFix(
        position_m=np.zeros(3),
        covariance=np.eye(3) * 4.0,
        frame="f",
        confidence=0.9,
        source="A",
        n_inliers=12,
    )
    assert fix.position_cov().shape == (3, 3)
    assert fix.confidence == 0.9  # never used as sigma
