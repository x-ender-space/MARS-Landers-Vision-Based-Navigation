"""Head B nadir-PnP core: pose recovery, outlier rejection, silence-when-unsure, honest covariance."""
from __future__ import annotations

import numpy as np

from velarya.head_b.catalog import Correspondence
from velarya.head_b.pnp import solve_pnp_nadir

F = 1000.0  # focal px
PP = (256.0, 256.0)  # principal point
H = 1000.0  # altitude m


def _corr(world_xy, cam_xy, noise=0.0, rng=None) -> Correspondence:
    """Project a world point through a nadir camera at cam_xy: uv = pp + (world-cam)/H*f."""
    uv = np.array(PP) + (np.asarray(world_xy, float) - np.asarray(cam_xy, float)) / H * F
    if noise and rng is not None:
        uv = uv + rng.normal(0.0, noise, 2)
    return Correspondence(world_xy=np.asarray(world_xy, float), image_uv=uv, score=1.0)


def test_pnp_recovers_position_exact():
    cam = np.array([120.0, -80.0])
    rng = np.random.default_rng(0)
    worlds = rng.uniform(-400, 400, size=(8, 2)) + cam
    r = solve_pnp_nadir([_corr(w, cam) for w in worlds], focal_px=F, principal_pt=PP, altitude_m=H)
    assert r is not None
    assert np.linalg.norm(r.position_xy_m - cam) < 1e-6
    assert r.n_inliers == 8


def test_pnp_rejects_outliers_majority_wrong():
    cam = np.array([50.0, 50.0])
    rng = np.random.default_rng(1)
    corrs = [_corr(rng.uniform(-300, 300, 2) + cam, cam) for _ in range(6)]  # 6 true
    for _ in range(4):  # 4 mismatches: valid pixel, wrong catalog world -> scattered votes
        corrs.append(Correspondence(world_xy=rng.uniform(-300, 300, 2) + cam,
                                    image_uv=np.array(PP) + rng.uniform(-200, 200, 2), score=1.0))
    r = solve_pnp_nadir(corrs, focal_px=F, principal_pt=PP, altitude_m=H, inlier_tol_m=8.0)
    assert r is not None
    assert r.n_inliers >= 6
    assert np.linalg.norm(r.position_xy_m - cam) < 8.0


def test_pnp_none_below_three():
    assert solve_pnp_nadir([], focal_px=F, principal_pt=PP, altitude_m=H) is None
    one = [_corr(np.array([10.0, 10.0]), np.array([0.0, 0.0]))]
    assert solve_pnp_nadir(one, focal_px=F, principal_pt=PP, altitude_m=H) is None


def test_pnp_silent_without_consensus():
    """Scattered (all-mismatch) correspondences must produce None, not a wrong fix."""
    rng = np.random.default_rng(2)
    corrs = [Correspondence(world_xy=rng.uniform(-500, 500, 2),
                            image_uv=np.array(PP) + rng.uniform(-200, 200, 2), score=1.0) for _ in range(6)]
    r = solve_pnp_nadir(corrs, focal_px=F, principal_pt=PP, altitude_m=H, inlier_tol_m=1.0)
    assert r is None


def test_pnp_covariance_grows_with_noise():
    cam = np.array([0.0, 0.0])

    def median_trace(noise: float) -> float:
        tr = []
        for s in range(20):
            rng = np.random.default_rng(100 + s)
            worlds = rng.uniform(-400, 400, size=(10, 2))
            corrs = [_corr(w, cam, noise, rng) for w in worlds]
            r = solve_pnp_nadir(corrs, focal_px=F, principal_pt=PP, altitude_m=H, inlier_tol_m=1e9)
            tr.append(float(np.trace(r.cov_xy_m)))
        return float(np.median(tr))

    assert median_trace(2.0) > median_trace(0.2)  # honest: noisier detections -> larger covariance


def test_pnp_covariance_calibrated_nees():
    """NEES of the geometric covariance ≈ 2 (2-DOF) -> the reported σ is honest, not over-confident."""
    cam = np.array([0.0, 0.0])
    nees = []
    for s in range(400):
        rng = np.random.default_rng(1000 + s)
        worlds = rng.uniform(-400, 400, size=(12, 2))
        corrs = [_corr(w, cam, 1.0, rng) for w in worlds]
        r = solve_pnp_nadir(corrs, focal_px=F, principal_pt=PP, altitude_m=H,
                            inlier_tol_m=1e9, reg_cov_m2=0.0)
        e = r.position_xy_m - cam
        nees.append(float(e @ np.linalg.solve(r.cov_xy_m, e)))
    mean_nees = float(np.mean(nees))
    assert 1.3 < mean_nees < 3.0, f"NEES={mean_nees:.2f} (want ~2 for 2-DOF)"
