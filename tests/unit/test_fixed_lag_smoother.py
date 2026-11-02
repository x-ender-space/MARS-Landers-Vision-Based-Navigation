"""Fixed-lag smoother (gate layer 4): tracks a trajectory, resists a single anomalous frame better
than a per-frame EKF (joint-window optimisation), and is interface-compatible with the Estimator."""
from __future__ import annotations

import numpy as np

from velarya.common.types import PoseFix
from velarya.estimator.ekf import PhaseAwareEKF
from velarya.estimator.factor_graph import FixedLagSmoother
from velarya.estimator.fuse import Estimator
from velarya.estimator.state import NavState, Phase


def _init() -> NavState:
    mean = np.array([0.0, 0.0, 1000.0, 10.0, 5.0, 0.0])
    cov = np.diag([50.0**2] * 3 + [5.0, 5.0, 5.0])
    return NavState(mean=mean.copy(), cov=cov.copy(), phase=Phase.POWERED)


def _truth(k: int) -> np.ndarray:
    return np.array([10.0 * k, 5.0 * k, 1000.0])


def _fix(p, sigma=3.0) -> PoseFix:
    return PoseFix(position_m=np.array(p, float), covariance=np.eye(3) * sigma**2,
                   frame="f", confidence=0.9, source="A")


def _run(make_est, anomaly_step=None, anomaly=None) -> np.ndarray:
    est = make_est()
    errs = []
    for k in range(15):
        est.predict(1.0)
        p = _truth(k) + np.array([1.0, -1.0, 0.0])  # small deterministic measurement bias
        sigma = 3.0
        if anomaly_step == k:
            p = _truth(k) + anomaly
            sigma = 2.0  # reported overconfident -> the dangerous "slipped-through" outlier
        est.update(_fix(p, sigma=sigma))
        est.update_altimeter(1000.0, 2.0)
        errs.append(float(np.linalg.norm(est.state.position[:2] - _truth(k)[:2])))
    return np.array(errs)


def test_smoother_tracks_trajectory():
    e = _run(lambda: FixedLagSmoother(_init()))
    assert e[-1] < 6.0  # tracks the constant-velocity path to a few metres


def test_smoother_retrospectively_corrects_anomalous_node():
    """The smoother's defining property (a filter cannot do this): future good frames pull a past
    anomalous node back toward truth via joint-window re-optimisation."""
    sm = FixedLagSmoother(_init(), window=20)  # large window -> no trimming over this run

    def step(k, p, sigma):
        sm.predict(1.0)
        sm.update(_fix(p, sigma=sigma))
        sm.update_altimeter(1000.0, 2.0)

    for k in range(6):
        step(k, _truth(k) + np.array([1.0, -1.0, 0.0]), 3.0)
    step(6, _truth(6) + np.array([40.0, 0.0, 0.0]), 2.0)  # overconfident anomaly at step 6
    node = 7  # init(0) + 7 predicts -> the step-6 node sits at index 7
    err_immediate = float(np.linalg.norm(sm._means[node][:2] - _truth(6)[:2]))

    for k in range(7, 12):  # five subsequent good frames
        step(k, _truth(k) + np.array([1.0, -1.0, 0.0]), 3.0)
    err_later = float(np.linalg.norm(sm._means[node][:2] - _truth(6)[:2]))

    assert err_later < err_immediate       # future frames retrospectively correct the anomalous node
    assert err_later < 0.6 * 40.0          # substantially pulled back from the 40 m anomaly (>40%)


def test_smoother_interface_parity_with_estimator():
    est = Estimator(FixedLagSmoother(_init()))  # Estimator drives predict/update/state
    out = est.step([_fix(_truth(0))], dt=1.0)
    assert out.position.shape == (3,)
