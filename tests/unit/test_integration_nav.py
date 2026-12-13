"""End-to-end nav slice: frozen FM -> Head A + Head B fixes -> gated fusion -> NavOutput.

Exercises the full runtime pipeline shape on synthetic data (TRN §3), proving the seams line
up: both heads emit metric PoseFixes that the gross-error gate fuses into one estimate.
"""

from __future__ import annotations

import numpy as np

from velarya.common.types import PoseFix, StatePrior
from velarya.estimator.ekf import PhaseAwareEKF
from velarya.estimator.fuse import Estimator
from velarya.estimator.gate import TerrainPrior
from velarya.estimator.state import NavState, Phase
from velarya.head_a.head_a import HeadA, ReferenceView
from velarya.head_b.catalog import Correspondence
from velarya.head_b.pnp import solve_pnp_nadir


def test_two_head_pipeline_fuses_to_truth():
    rng = np.random.default_rng(0)
    truth_xy = np.array([100.0, 200.0])
    alt = 1000.0
    prior = StatePrior(
        mean=np.array([truth_xy[0] + 8, truth_xy[1] - 6, alt, 0, 0, 0], float),
        cov=np.diag([40.0**2] * 3 + [1, 1, 1]).astype(float),
    )

    # --- Head A: render-and-compare. Reference rendered at the prior; the live frame is the
    # reference shifted by (prior-truth)/gsd, so position = prior - shift*gsd lands on truth.
    ref_img = rng.normal(size=(64, 64))
    gsd = 2.0
    dx = int(round((prior.position()[0] - truth_xy[0]) / gsd))
    dy = int(round((prior.position()[1] - truth_xy[1]) / gsd))
    live = np.roll(np.roll(ref_img, dy, axis=0), dx, axis=1)
    fix_a = HeadA(min_corr=0.3).fix(live, prior, ReferenceView(ref_img, gsd))
    assert fix_a is not None

    # --- Head B: PnP from exact crater correspondences at the true camera position.
    f, pp = 400.0, (64.0, 64.0)
    world = np.array([[120, 210], [60, 260], [150, 140], [90, 250]], float)
    corrs = [
        Correspondence(np.array(pp) + (w - truth_xy) / alt * f, w, 1.0) for w in world
    ]
    pnp = solve_pnp_nadir(corrs, focal_px=f, principal_pt=pp, altitude_m=alt)
    assert pnp is not None
    pos_b = prior.position().copy()
    pos_b[:2] = pnp.position_xy_m
    cov_b = np.zeros((3, 3))
    cov_b[:2, :2] = pnp.cov_xy_m
    cov_b[2, 2] = 1e6
    fix_b = PoseFix(pos_b, cov_b, prior.frame, 0.8, "B", pnp.n_inliers)

    # --- fuse through the gate + EKF
    est = Estimator(PhaseAwareEKF(NavState(prior.mean.copy(), prior.cov.copy(), Phase.PARACHUTE)))
    out = est.step(
        [fix_a, fix_b],
        dt=1.0,
        altimeter=(alt, 1.0),
        terrain_prior=TerrainPrior(crater_density=1.0, texture=1.0),
    )
    # both heads expected and firing, consistent -> high confidence, estimate near truth
    assert out.confidence_calibrated > 0.9
    assert np.linalg.norm(out.position[:2] - truth_xy) < 15.0
