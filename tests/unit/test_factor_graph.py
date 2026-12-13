from __future__ import annotations

import numpy as np

from velarya.common.types import PoseFix
from velarya.estimator.factor_graph import FixedLagSmoother
from velarya.estimator.fuse import Estimator
from velarya.estimator.state import NavState


def _state():
    mean = np.array([0.0, 0.0, 1000.0, 10.0, 0.0, -5.0], float)  # moving
    cov = np.diag([20.0**2] * 3 + [1.0, 1.0, 1.0]).astype(float)
    return NavState(mean=mean, cov=cov)


def _fix(pos, sigma=5.0, source="A"):
    return PoseFix(np.array(pos, float), np.eye(3) * sigma**2, "f", 0.9, source)


def test_smoother_reduces_measurement_noise():
    rng = np.random.default_rng(0)
    sm = FixedLagSmoother(_state(), window=8)
    truth = []
    errs = []
    pos = np.array([0.0, 0.0, 1000.0])
    vel = np.array([10.0, 0.0, -5.0])
    for _ in range(8):
        sm.predict(dt=1.0)
        pos = pos + vel
        truth.append(pos.copy())
        meas = pos + rng.normal(scale=5.0, size=3)
        sm.update(_fix(tuple(meas), sigma=5.0))
        errs.append(np.linalg.norm(sm.state.position - pos))
    # smoothed final error should be comfortably below the 5 m measurement noise
    assert errs[-1] < 5.0


def test_smoother_is_drop_in_for_estimator():
    est = Estimator(FixedLagSmoother(_state(), window=6))
    out = est.step(
        [_fix((10.0, 0.0, 995.0), source="A"), _fix((10.0, 0.0, 995.0), source="B")],
        dt=1.0,
    )
    assert out.confidence_calibrated > 0.9  # two consistent heads -> high
    assert out.covariance.shape == (3, 3)


def test_smoother_window_trims():
    sm = FixedLagSmoother(_state(), window=4)
    for _ in range(10):
        sm.predict(dt=1.0)
        sm.update(_fix((0.0, 0.0, 1000.0)))
    assert len(sm._means) <= 4
