"""Head A v3 (6-DoF direct alignment) — accuracy, covariance honesty, silence."""

import warnings

import numpy as np
import pytest

from velarya.bench.synthetic import AppearanceGap, _appearance, make_terrain
from velarya.geometry import PinholeCamera, exp_so3, render_view
from velarya.geometry.se3 import nadir_rotation, rot_x
from velarya.head_a.pose_align import PoseAlignConfig, PosePrior, align_pose

warnings.filterwarnings("ignore", category=RuntimeWarning)


@pytest.fixture(scope="module")
def terrain():
    return make_terrain(n=1000, gsd=2.0, seed=3)


def _trial(T, k, prior_sigma=60.0, gap=True):
    r = np.random.default_rng(k)
    cam = PinholeCamera.from_fov(60, 160)
    R_true = nadir_rotation(r.uniform(0, 6.28)) @ rot_x(np.radians(r.uniform(0, 20)))
    C_true = np.array([r.uniform(-150, 150), r.uniform(-150, 150), r.uniform(600, 1200)])
    img = render_view(T, cam, R_true, C_true).image
    if gap:
        sh = render_view(T, cam, R_true, C_true, shading=np.array([0.5, 0.3, 0.81])).image
        live = _appearance(img, sh, AppearanceGap(), r)
    else:
        live = np.nan_to_num(img, nan=0.5)
    C0 = C_true + np.r_[r.normal(0, prior_sigma, 2), r.normal(0, 5)]
    R0 = R_true @ exp_so3(r.normal(0, np.radians(0.2), 3))
    ref = render_view(T, cam, R0, C0)
    pr = PosePrior(R0, C0, np.full(3, np.radians(0.3)), np.diag([200.0**2, 200.0**2, 20.0**2]))
    return align_pose(live, ref, pr), C_true


def test_recovers_metric_position_through_appearance_gap(terrain):
    errs = []
    for k in range(6):
        res, C_true = _trial(terrain, k)
        assert res is not None
        errs.append(np.linalg.norm(res.C[:2] - C_true[:2]))
    assert np.median(errs) < 5.0, errs  # prior errors ~60-120 m; ground pixel ~4-8 m
    assert max(errs) < 20.0, errs


def test_covariance_not_overconfident(terrain):
    nees = []
    for k in range(10, 18):
        res, C_true = _trial(terrain, k, gap=False)
        e = res.C - C_true
        nees.append(e @ np.linalg.solve(res.cov_pos, e))
    assert np.mean(nees) < 3.0 * 3  # 3-DOF ideal mean 3; allow model slack but catch gross overconfidence


def test_silent_without_valid_reference():
    cam = PinholeCamera.from_fov(60, 64)
    T = make_terrain(n=200, gsd=2.0, seed=1)
    ref = render_view(T, cam, nadir_rotation(0), np.array([5000.0, 5000.0, 500.0]))  # looks off-map
    pr = PosePrior(nadir_rotation(0), np.array([5000.0, 5000.0, 500.0]))
    assert align_pose(np.zeros((64, 64)), ref, pr, cfg=PoseAlignConfig(search=False)) is None
