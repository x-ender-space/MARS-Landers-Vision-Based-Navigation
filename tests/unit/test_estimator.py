from __future__ import annotations

import numpy as np

from velarya.common.types import GateFlag, PoseFix
from velarya.estimator.ekf import PhaseAwareEKF
from velarya.estimator.fuse import Estimator
from velarya.estimator.gate import (
    ConfidenceLevel,
    GrossErrorGate,
    TerrainPrior,
    chi2_threshold,
    nis,
)
from velarya.estimator.state import NavState, Phase, ProcessModelRegistry


def _state(pos=(0.0, 0.0, 1000.0), pos_sigma=10.0) -> NavState:
    mean = np.array(list(pos) + [0.0, 0.0, 0.0], float)
    cov = np.diag([pos_sigma**2] * 3 + [1.0, 1.0, 1.0]).astype(float)
    return NavState(mean=mean, cov=cov)


def _fix(pos, sigma=5.0, source="A", conf=0.9) -> PoseFix:
    return PoseFix(
        position_m=np.array(pos, float),
        covariance=np.eye(3) * sigma**2,
        frame="f",
        confidence=conf,
        source=source,
    )


# --- primitives --------------------------------------------------------------


def test_nis_zero_at_prior_mean():
    st = _state()
    f = _fix((0.0, 0.0, 1000.0))
    assert nis(f, st) < 1e-9


def test_chi2_threshold_monotone_in_alpha():
    assert chi2_threshold(3, 1e-4) > chi2_threshold(3, 1e-2)


# --- layer 1: per-measurement NIS gate ---------------------------------------


def test_gross_outlier_rejected_single_head():
    gate = GrossErrorGate()
    st = _state(pos_sigma=10.0)
    f = _fix((500.0, 0.0, 1000.0))  # 50 sigma off
    d = gate.evaluate([f], st)
    assert d.action == "coast"
    assert GateFlag.COASTING in d.flags


def test_lone_good_fix_accepted_medium():
    gate = GrossErrorGate()
    st = _state()
    f = _fix((2.0, 1.0, 1000.0), sigma=5.0)
    d = gate.evaluate([f], st)
    assert d.action == "fuse"
    assert d.confidence == ConfidenceLevel.MEDIUM
    assert GateFlag.SINGLE_HEAD in d.flags
    assert d.accepted[0].source == "A"


# --- layer 2: cross-head ------------------------------------------------------


def test_both_heads_consistent_high_and_both_accepted():
    gate = GrossErrorGate()
    st = _state()
    fa = _fix((1.0, 0.0, 1000.0), source="A")
    fb = _fix((-1.0, 0.5, 1000.0), source="B")
    d = gate.evaluate([fa, fb], st)
    assert d.confidence == ConfidenceLevel.HIGH
    assert len(d.accepted) == 2


def test_both_pass_prior_but_disagree_prior_breaks_tie():
    # Wide prior so both individually pass layer 1, but they disagree with each other
    # (tight per-fix covariances make the cross-head Mahalanobis large).
    gate = GrossErrorGate()
    st = _state(pos_sigma=100.0)
    fa = _fix((20.0, 0.0, 1000.0), sigma=1.0, source="A")
    fb = _fix((-20.0, 0.0, 1000.0), sigma=1.0, source="B")
    d = gate.evaluate([fa, fb], st)
    assert GateFlag.CROSS_HEAD_INCONSISTENT in d.flags
    assert len(d.accepted) == 1  # only the prior-consistent one survives


# --- layer 3: availability expectation ---------------------------------------


def test_expected_silent_demotes_confidence():
    gate = GrossErrorGate()
    st = _state()
    fa = _fix((1.0, 0.0, 1000.0), source="A")
    # terrain expects BOTH A and B, but only A fired
    terrain = TerrainPrior(crater_density=1.0, texture=1.0)
    d = gate.evaluate([fa], st, terrain)
    assert GateFlag.EXPECTED_SILENT in d.flags
    assert d.confidence == ConfidenceLevel.LOW  # demoted from MEDIUM


def test_unexpected_firing_flagged():
    gate = GrossErrorGate()
    st = _state()
    fb = _fix((1.0, 0.0, 1000.0), source="B")
    # terrain expects only A (texture), but B fired
    terrain = TerrainPrior(crater_density=0.0, texture=1.0)
    d = gate.evaluate([fb], st, terrain)
    assert GateFlag.UNEXPECTED_FIRING in d.flags


# --- statistical: false-accept of gross errors is rare (P(gross) target) -----


def test_gross_errors_essentially_never_accepted():
    rng = np.random.default_rng(0)
    gate = GrossErrorGate(nis_alpha=1e-4)
    st = _state(pos_sigma=10.0)
    accepted = 0
    trials = 8000
    for _ in range(trials):
        # gross error: offset ~ 80 m (8 sigma) in a random direction
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        f = _fix(tuple(st.position + 80.0 * direction), sigma=5.0)
        if gate.evaluate([f], st).action == "fuse":
            accepted += 1
    assert accepted == 0  # 8-sigma gross errors are rejected outright at alpha=1e-4


def test_true_inliers_mostly_accepted():
    rng = np.random.default_rng(1)
    gate = GrossErrorGate(nis_alpha=1e-3)
    st = _state(pos_sigma=10.0)
    S = st.position_cov + np.eye(3) * 25.0
    L = np.linalg.cholesky(S)
    passed = 0
    trials = 3000
    for _ in range(trials):
        pos = st.position + L @ rng.normal(size=3)
        f = _fix(tuple(pos), sigma=5.0)
        if gate.evaluate([f], st).action == "fuse":
            passed += 1
    # false-rejection rate ~ alpha, so acceptance should be well above 0.99
    assert passed / trials > 0.985


# --- EKF ---------------------------------------------------------------------


def test_predict_inflates_update_deflates():
    ekf = PhaseAwareEKF(_state(pos_sigma=10.0))
    p0 = np.trace(ekf.state.position_cov)
    ekf.predict(dt=1.0)
    assert np.trace(ekf.state.position_cov) >= p0  # prediction never shrinks position cov
    ekf.update(_fix((0.0, 0.0, 1000.0), sigma=2.0))
    assert np.trace(ekf.state.position_cov) < p0  # measurement tightens it


def test_altimeter_reduces_z_variance():
    ekf = PhaseAwareEKF(_state(pos_sigma=50.0))
    z0 = ekf.state.cov[2, 2]
    ekf.update_altimeter(1000.0, sigma_m=1.0)
    assert ekf.state.cov[2, 2] < z0


def test_phase_switches_process_noise():
    reg = ProcessModelRegistry()
    _, q_para = reg.get(Phase.PARACHUTE)(1.0)
    _, q_pow = reg.get(Phase.POWERED)(1.0)
    assert np.trace(q_para) > np.trace(q_pow)  # parachute is rougher


# --- integration -------------------------------------------------------------


def test_estimator_coasts_then_fuses():
    est = Estimator(PhaseAwareEKF(_state()))
    # a gross outlier -> coast, low confidence
    out = est.step([_fix((900.0, 0.0, 1000.0))], dt=1.0)
    assert out.confidence_calibrated < 0.2
    assert GateFlag.COASTING in out.gate_flags
    # a good two-head frame -> fuse, high confidence
    out2 = est.step(
        [_fix((1.0, 0.0, 1000.0), source="A"), _fix((-1.0, 0.0, 1000.0), source="B")],
        dt=0.5,
    )
    assert out2.confidence_calibrated > 0.9
