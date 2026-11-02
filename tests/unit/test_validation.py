"""Aerospace-grade validation: filter consistency, confidence calibration, covariance honesty.

All pure simulation — the checks that matter before trusting the estimator on real frames.
"""

from __future__ import annotations

import numpy as np

from velarya.common.types import PoseFix
from velarya.estimator.consistency import (
    anees,
    anees_chi2_bounds,
    expected_calibration_error,
    nees,
    reliability_curve,
)
from velarya.estimator.ekf import PhaseAwareEKF
from velarya.estimator.state import NavState, Phase, ProcessModelRegistry
from velarya.head_a.render_compare import align_translation
from velarya.head_b.catalog import Correspondence
from velarya.head_b.pnp import solve_pnp_nadir

# --- filter consistency (NEES) ----------------------------------------------


def test_ekf_is_consistent_anees_within_chi2_bounds():
    rng = np.random.default_rng(0)
    reg = ProcessModelRegistry()
    dt = 1.0
    F, Q = reg.get(Phase.PARACHUTE)(dt)
    R = np.eye(3) * 9.0  # position measurement noise (3 m sigma)
    H = np.zeros((3, 6))
    H[:3, :3] = np.eye(3)
    P0 = np.diag([20.0**2] * 3 + [2.0, 2.0, 2.0])
    Lq = np.linalg.cholesky(Q + np.eye(6) * 1e-9)
    Lr = np.linalg.cholesky(R)
    L0 = np.linalg.cholesky(P0)

    n_runs, n_steps = 120, 8
    final_nees = []
    for _ in range(n_runs):
        x_true = L0 @ rng.normal(size=6)  # truth drawn from the prior
        ekf = PhaseAwareEKF(NavState(np.zeros(6), P0.copy(), Phase.PARACHUTE))
        for _ in range(n_steps):
            x_true = F @ x_true + Lq @ rng.normal(size=6)
            ekf.predict(dt)
            z = H @ x_true + Lr @ rng.normal(size=3)
            ekf.update(PoseFix(z, R.copy(), "f", 0.9, "A"))
        err = x_true - ekf.state.mean
        final_nees.append(nees(err, ekf.state.cov))

    avg = float(np.mean(final_nees))
    lo, hi = anees_chi2_bounds(dim=6, n_runs=n_runs, alpha=0.01)
    assert lo < avg < hi  # consistent: covariance neither optimistic nor pessimistic


def test_nees_detects_optimistic_covariance():
    # an artificially shrunk covariance (overconfident) inflates NEES far above the dim
    rng = np.random.default_rng(1)
    errs = [rng.normal(size=3) for _ in range(200)]
    honest = [np.eye(3) for _ in range(200)]
    optimistic = [np.eye(3) * 0.01 for _ in range(200)]
    assert anees(errs, honest) < anees(errs, optimistic)
    lo, hi = anees_chi2_bounds(dim=3, n_runs=200)
    assert anees(errs, optimistic) > hi  # flagged as inconsistent


# --- confidence calibration --------------------------------------------------


def test_reliability_curve_monotonic_for_calibrated_source():
    rng = np.random.default_rng(2)
    conf = rng.uniform(0, 1, size=2000)
    correct = rng.uniform(0, 1, size=2000) < conf  # accuracy == confidence (calibrated)
    curve = reliability_curve(conf, correct, n_bins=5)
    accs = [a for _, a, _ in curve]
    assert accs == sorted(accs)  # accuracy rises with confidence
    assert expected_calibration_error(conf, correct) < 0.1


def test_ece_large_for_overconfident_source():
    rng = np.random.default_rng(3)
    conf = np.full(1000, 0.95)  # always claims 95%
    correct = rng.uniform(0, 1, size=1000) < 0.5  # but only 50% right
    assert expected_calibration_error(conf, correct) > 0.3  # badly miscalibrated


# --- covariance honesty under degeneracy ------------------------------------


def test_head_a_covariance_inflates_on_low_texture():
    rng = np.random.default_rng(4)
    textured = rng.normal(size=(64, 64))
    live_t = np.roll(textured, 3, axis=1)
    # low-texture: smooth gradient + tiny noise (weak, broad correlation peak)
    yy, xx = np.mgrid[0:64, 0:64]
    smooth = (xx + yy).astype(float) / 128 + 0.01 * rng.normal(size=(64, 64))
    live_s = np.roll(smooth, 3, axis=1)

    cov_t = np.trace(align_translation(live_t, textured).cov_px)
    cov_s = np.trace(align_translation(live_s, smooth).cov_px)
    assert cov_s > cov_t  # honest: weak texture -> larger (not smaller) covariance


def test_head_b_covariance_shrinks_with_more_craters():
    f, pp, alt = 400.0, (0.0, 0.0), 1000.0
    cam = np.array([10.0, -5.0])

    def fix_from(world):
        corrs = [
            Correspondence(np.array(pp) + (w - cam) / alt * f, w, 1.0) for w in world
        ]
        return solve_pnp_nadir(corrs, focal_px=f, principal_pt=pp, altitude_m=alt)

    rng = np.random.default_rng(5)
    few = rng.uniform(-100, 100, size=(3, 2))
    many = rng.uniform(-100, 100, size=(20, 2))
    cov_few = np.trace(fix_from(few).cov_xy_m)
    cov_many = np.trace(fix_from(many).cov_xy_m)
    assert cov_many <= cov_few  # more geometry -> tighter covariance
