"""Matchers + metric pose solvers."""

import warnings

import numpy as np

from velarya.bench.synthetic import make_terrain
from velarya.geometry import PinholeCamera, exp_so3, render_view
from velarya.geometry.se3 import nadir_rotation, rot_x
from velarya.matching import available_matchers, get_matcher, position_from_bearings, solve_pnp
from velarya.matching.base import match_to_fix

warnings.filterwarnings("ignore", category=RuntimeWarning)


def _scene(n=60, seed=0):
    rng = np.random.default_rng(seed)
    X = np.c_[rng.uniform(-300, 300, (n, 2)), rng.uniform(-20, 20, n)]
    C = np.array([30.0, -40.0, 800.0])
    R = nadir_rotation(0.7) @ rot_x(np.radians(12))
    return X, C, R


def test_position_from_bearings_exact_and_robust():
    X, C, R = _scene()
    b = X - C
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    sol = position_from_bearings(X, b)
    assert np.allclose(sol.C, C, atol=1e-3)
    rng = np.random.default_rng(1)
    bad = rng.choice(len(X), 20, replace=False)  # 33 % outliers
    b2 = b.copy()
    b2[bad] = rng.normal(size=(20, 3))
    b2 /= np.linalg.norm(b2, axis=1, keepdims=True)
    sol = position_from_bearings(X, b2, sigma_px_rad=1e-3)
    assert np.linalg.norm(sol.C - C) < 0.5
    assert not sol.inliers[bad].any()


def test_bearing_covariance_calibrated():
    X, C, R = _scene(n=80)
    rng = np.random.default_rng(2)
    nees = []
    sig = 1e-3
    for k in range(60):
        b = X - C
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        b = b + rng.normal(0, sig / np.sqrt(2), b.shape)  # ~sig rad angular noise
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        s = position_from_bearings(X, b, sigma_px_rad=sig * 0.1, thresh_rad=10 * sig, seed=k)
        e = s.C - C
        nees.append(e @ np.linalg.solve(s.cov, e))
    assert 1.0 < np.mean(nees) < 6.0  # ideal 3


def test_pnp_recovers_full_pose():
    X, C, R = _scene()
    cam = PinholeCamera.from_fov(70, 640)
    uv, ok = cam.project((X - C) @ R)
    sol = solve_pnp(X[ok], uv[ok] + np.random.default_rng(3).normal(0, 0.3, uv[ok].shape), cam)
    assert np.linalg.norm(sol.C - C) < 2.0
    assert np.degrees(np.linalg.norm(np.array(exp_so3(np.zeros(3))) - R.T @ sol.R_wc)) < 1.0


def test_zncc_matcher_to_metric_fix():
    T = make_terrain(n=900, gsd=2.0, seed=5)
    cam = PinholeCamera.from_fov(60, 192)
    R = nadir_rotation(0.3)
    C_true = np.array([20.0, -10.0, 900.0])
    live = np.nan_to_num(render_view(T, cam, R, C_true).image, nan=0.5) * 0.8 + 0.1
    C0 = C_true + np.array([45.0, -30.0, 0.0])
    ref = render_view(T, cam, R, C0)
    m = get_matcher("zncc").match(live, np.nan_to_num(ref.image), ref.valid)
    assert len(m) > 20
    fx = match_to_fix(m, ref, R)
    assert fx is not None and np.linalg.norm(fx.C[:2] - C_true[:2]) < 5.0


def test_registry_lists_matchers():
    av = available_matchers()
    assert av["zncc"] is True
    assert {"sift", "loftr", "lightglue", "roma"} <= set(av)
