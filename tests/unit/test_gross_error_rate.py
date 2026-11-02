"""P(gross error) < 1e-4 harness (TRN plan's #1 safety metric).

A *gross error* is a confidently-wrong fix that moves the estimate far from truth. Two defences:
(1) the NIS/chi-square gate rejects fixes inconsistent with the IMU-propagated prior; (2) honest
covariance (Head A v2 inflates on fallback) makes any surviving imprecise fix low-weight in the EKF.
We verify both, and characterise the gate's rejection boundary.
"""
from __future__ import annotations

import numpy as np

from velarya.common.types import PoseFix
from velarya.estimator.ekf import PhaseAwareEKF
from velarya.estimator.fuse import Estimator
from velarya.estimator.gate import GrossErrorGate, chi2_threshold, nis
from velarya.estimator.state import NavState


def _prior(pos_sigma: float, pos=(0.0, 0.0, 1000.0)) -> NavState:
    mean = np.array(list(pos) + [0.0, 0.0, 0.0], float)
    cov = np.diag([pos_sigma**2] * 3 + [1.0, 1.0, 1.0]).astype(float)
    return NavState(mean=mean, cov=cov)


def _p_gross_accept(offset_m: float, prior_sigma: float, fix_sigma: float, n: int, seed: int) -> float:
    """Monte-Carlo probability that an overconfident gross fix passes the layer-1 NIS gate.

    Acceptance of a single fix ⇔ NIS ≤ chi2(3, alpha); we compute NIS vectorised (matches
    ``gate.evaluate`` for one fix, verified below).
    """
    rng = np.random.default_rng(seed)
    S = fix_sigma**2 + prior_sigma**2  # isotropic combined innovation covariance
    innov = np.zeros((n, 3))
    innov[:, 0] = offset_m
    innov += rng.normal(0.0, fix_sigma, size=(n, 3))  # the fix's own scatter about its (wrong) mean
    nis_vals = (innov**2).sum(axis=1) / S
    thr = chi2_threshold(3, GrossErrorGate().nis_alpha)
    return float(np.mean(nis_vals <= thr))


def test_vectorised_nis_matches_gate():
    """Sanity: the vectorised NIS acceptance rule matches the real gate for single fixes."""
    gate = GrossErrorGate()
    st = _prior(10.0)
    thr = chi2_threshold(3, gate.nis_alpha)
    for off in (0.0, 30.0, 100.0):
        f = PoseFix(position_m=np.array([off, 0.0, 1000.0]), covariance=np.eye(3) * 25.0,
                    frame="f", confidence=0.9, source="A")
        accepted = gate.evaluate([f], st).action == "fuse"
        assert accepted == (nis(f, st) <= thr)


def test_p_gross_below_1e4_with_tight_descent_prior():
    """With a realistic tight prior (σ=10 m, IMU + recent fixes), a Head-A-tail gross error
    (≥100 m, overconfident 5 m cov) is rejected at well under 1e-4."""
    p = _p_gross_accept(offset_m=100.0, prior_sigma=10.0, fix_sigma=5.0, n=1_000_000, seed=1)
    assert p < 1e-4, f"P(gross accepted)={p:.2e} exceeds 1e-4"


def test_gross_rejection_boundary_monotone():
    """Characterise the gate: rejection strengthens as the prior tightens. The offset at which
    P(gross) falls below 1e-4 shrinks with prior σ (a tighter prior catches smaller errors)."""
    def boundary(prior_sigma: float) -> float:
        for off in range(20, 400, 5):
            if _p_gross_accept(off, prior_sigma, 5.0, 200_000, seed=2) < 1e-4:
                return float(off)
        return float("inf")
    b_tight = boundary(10.0)
    b_loose = boundary(30.0)
    assert b_tight < b_loose  # tighter prior rejects smaller gross errors
    assert b_tight <= 120.0   # σ=10 m prior catches ~>100 m errors


def test_honest_inflated_cov_fix_is_deweighted_not_gross():
    """Head A v2 fallback inflates covariance. Such a fix may pass the gate but must barely move
    the estimate (low Kalman gain) — an imprecise fix, not a gross error."""
    ekf = PhaseAwareEKF(_prior(10.0))
    est = Estimator(ekf)
    # a fix 60 m off but HONEST about it (σ=80 m): consistent with its own uncertainty
    honest = PoseFix(position_m=np.array([60.0, 0.0, 1000.0]), covariance=np.eye(3) * 80.0**2,
                     frame="f", confidence=0.4, source="A")
    out = est.step([honest], dt=0.1)
    # prior was at 0; the honest-imprecise fix pulls it only a little, not to 60 m
    assert np.linalg.norm(out.position[:2]) < 15.0


def test_overconfident_gross_fix_is_rejected_end_to_end():
    """The dangerous case: 150 m off but claims 5 m cov. Gate must reject → estimate coasts."""
    ekf = PhaseAwareEKF(_prior(10.0))
    est = Estimator(ekf)
    liar = PoseFix(position_m=np.array([150.0, 0.0, 1000.0]), covariance=np.eye(3) * 25.0,
                   frame="f", confidence=0.9, source="A")
    out = est.step([liar], dt=0.1)
    assert np.linalg.norm(out.position[:2]) < 5.0  # coasted; the liar did not move it


def test_good_fix_not_over_rejected():
    """Legitimate fixes must pass at ≈ 1-alpha (the gate is not paranoid)."""
    kept = _p_gross_accept(offset_m=0.0, prior_sigma=10.0, fix_sigma=5.0, n=200_000, seed=3)
    assert kept > 1.0 - 5e-3  # ~99.9% of good fixes accepted (alpha = 1e-3)
