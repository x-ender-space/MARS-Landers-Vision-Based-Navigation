"""NEES calibration for Head A: the reported covariance must be HONEST (never overconfident).

Flight-safety property: it is acceptable for the geometry-derived covariance to be conservative
(over-state uncertainty -> the EKF merely under-weights the fix), but it must NOT be overconfident
(under-state uncertainty -> the EKF over-trusts a fix -> gross error). We check NEES over successful
alignments under realistic appearance shift, and that the covariance scales with noise.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from velarya.head_a.render_compare import align_translation


def _pair(sigma_noise: float, tex_scale: float, S, seed: int):
    r = np.random.default_rng(seed)
    ref = gaussian_filter(r.standard_normal((80, 80)), tex_scale)
    ref = (ref - ref.min()) / (np.ptp(ref) + 1e-9)
    live = np.roll(np.roll(ref, S[1], axis=0), S[0], axis=1)
    # realistic descent appearance shift: gamma, contrast, haze, sensor noise
    live = np.clip(live, 1e-4, 1) ** r.uniform(0.7, 1.5)
    live = np.clip((live - 0.5) * r.uniform(0.8, 1.2) + 0.5, 0, 1)
    hz = r.uniform(0.1, 0.35)
    live = live * (1 - hz) + r.uniform(0.5, 0.8) * hz
    live = live + r.normal(0, sigma_noise, live.shape)
    a = align_translation(live, ref)
    e = a.shift_xy_px - np.array(S, float)
    nees = float(e @ np.linalg.solve(a.cov_px, e))
    return nees, float(np.linalg.norm(e)), float(np.trace(a.cov_px))


def test_head_a_covariance_not_overconfident():
    """Over successful alignments, mean NEES must stay well below the overconfidence regime.

    NEES ~2 is perfectly calibrated (2-DOF); NEES >> 2 means overconfident (dangerous). We require
    < 5 (a safety margin); in practice it is far smaller (conservative), which is flight-safe.
    """
    for sigma in (0.05, 0.15):
        nees, errs = [], []
        for s in range(300):
            r = np.random.default_rng(s)
            S = (int(r.integers(-4, 5)), int(r.integers(-4, 5)))
            n, e, _ = _pair(sigma, 2.5, S, 5000 + s)
            nees.append(n)
            errs.append(e)
        nees = np.array(nees)
        good = np.array(errs) < 3.0  # successful sub-3px alignments
        mean_nees_good = float(np.mean(nees[good]))
        assert mean_nees_good < 5.0, f"overconfident covariance: NEES_good={mean_nees_good:.2f}"


def test_head_a_covariance_scales_with_noise():
    """Honest uncertainty: noisier images -> larger reported covariance."""
    def median_trace(sigma: float) -> float:
        tr = []
        for s in range(60):
            r = np.random.default_rng(7000 + s)
            S = (int(r.integers(-3, 4)), int(r.integers(-3, 4)))
            _, _, t = _pair(sigma, 2.5, S, 7000 + s)
            tr.append(t)
        return float(np.median(tr))

    assert median_trace(0.3) > median_trace(0.05)
