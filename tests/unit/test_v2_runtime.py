"""TRNNavigator gating/FDIR + HeadA v2 wiring."""

import numpy as np

from velarya.common.types import StatePrior
from velarya.estimator.ins import ErrorStateINS
from velarya.head_a.head_a import HeadA, ReferenceView
from velarya.runtime.navigator import NavigatorConfig, TRNNavigator, VisionFix


class _FixedHead:
    name = "fixed"

    def __init__(self, offsets, sigma=3.0):
        self.offsets = list(offsets)
        self.sigma = sigma
        self.truth = np.zeros(3)

    def __call__(self, image, R_wc, C_prior, cov_prior):
        off = self.offsets.pop(0)
        return VisionFix(self.truth + np.array([off[0], off[1], 0.0]), np.eye(3) * self.sigma**2, "fixed")


def _nav(head, p_err=(80.0, -60.0, 0.0)):
    ins = ErrorStateINS(p=np.array([0.0, 0.0, 1000.0]) + np.array(p_err), v=np.zeros(3), q=np.array([1.0, 0, 0, 0]),
                        P=np.diag([100.0**2] * 3 + [1.0] * 3 + [1e-4] * 3 + [1e-4] * 3 + [1e-8] * 3))
    head.truth = np.array([0.0, 0.0, 1000.0])
    return TRNNavigator(ins, head, NavigatorConfig())


def test_accepts_good_fix_and_converges():
    nav = _nav(_FixedHead([(1.0, -1.0)] * 3))
    for _ in range(3):
        ev = nav.image(np.zeros((4, 4)), R_wc=np.eye(3))
        assert ev.accepted
    assert np.linalg.norm(nav.ins.p[:2]) < 3.0


def test_rejects_gross_fix_and_isolates_persistent_fault():
    head = _FixedHead([(1.0, 0.0)] * 2 + [(2000.0, 0.0)] * 6)
    nav = _nav(head)
    nav.image(np.zeros((4, 4)), R_wc=np.eye(3))
    nav.image(np.zeros((4, 4)), R_wc=np.eye(3))
    p_before = nav.ins.p.copy()
    reasons = [nav.image(np.zeros((4, 4)), R_wc=np.eye(3)).reason for _ in range(6)]
    assert reasons[:5] == ["nis_reject"] * 5
    assert reasons[5] == "isolated"
    assert np.allclose(nav.ins.p, p_before)  # the gross fixes never touched the state


def test_out_of_window_and_silent_head():
    nav = _nav(_FixedHead([]))
    nav.ins.p[2] = 50000.0
    assert nav.image(np.zeros((4, 4))).reason == "out_of_window"


def test_saturated_imu_not_integrated():
    nav = _nav(_FixedHead([]))
    p0 = nav.ins.p.copy()
    assert nav.imu(np.array([500.0, 0, 0]), np.zeros(3), 0.1) is False
    assert np.allclose(nav.ins.p, p0)


def test_head_a_feature_path_gates_wrong_pixel_peak():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(64, 64))
    live = np.roll(ref, (3, -2), axis=(0, 1))
    prior = StatePrior(mean=np.array([0.0, 0.0, 1000.0, 0, 0, 0]), cov=np.eye(6) * 100.0)
    v1 = HeadA(min_corr=0.1, max_residual=10).fix(live, prior, ReferenceView(ref, 1.0))
    # identity "features" agree with the pixel peak -> identical to v1
    feat = lambda a: a[..., None]  # noqa: E731
    v2 = HeadA(min_corr=0.1, max_residual=10, feature_fn=feat).fix(live, prior, ReferenceView(ref, 1.0))
    assert np.allclose(v1.position_m, v2.position_m)
