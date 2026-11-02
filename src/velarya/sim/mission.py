"""End-to-end mission rehearsal: fly the full runtime loop over a synthetic descent.

For each trajectory step it renders a live frame (photometry Stages A->D), forms the expected
view at the IMU-propagated prior, runs Head A (render-and-compare) and Head B (crater PnP),
gates + fuses them in the estimator, and records localization error vs the EDL budget. No data,
no GPU — this is the architecture's end-to-end self-test (TRN §3, §12).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from velarya.common.types import StatePrior
from velarya.estimator.ekf import PhaseAwareEKF
from velarya.estimator.fuse import Estimator
from velarya.estimator.gate import TerrainPrior
from velarya.estimator.state import NavState
from velarya.head_a.head_a import HeadA, ReferenceView
from velarya.head_b.catalog import CraterCatalog
from velarya.head_b.head_b import HeadB
from velarya.sim.trajectory import DescentTrajectory, TrajectoryConfig, sample_trajectory
from velarya.sim.world import SyntheticWorld, make_world
from velarya.synth.atmosphere.descent import AtmoParams, descent_atmosphere
from velarya.synth.sensor.sensor_model import SensorParams, render_sensor

# sun high (~58 deg elevation), nadir view (shared by world render + heads). A high sun keeps
# the gentle synthetic relief well-lit so craters — not shadow edges — are the dominant features.
_SUN = np.array([np.cos(np.deg2rad(58.0)), 0.0, np.sin(np.deg2rad(58.0))])
_VIEW = np.array([0.0, 0.0, 1.0])


@dataclass
class MissionReport:
    t: np.ndarray
    altitude_m: np.ndarray
    true_xy: np.ndarray  # (T, 2)
    est_xy: np.ndarray  # (T, 2)
    error_m: np.ndarray  # (T,)
    error_3sigma_m: np.ndarray  # (T,) horizontal 3-sigma from covariance
    confidence: np.ndarray  # (T,)
    heads_fired: list[tuple[bool, bool]] = field(default_factory=list)  # (A, B) per frame

    # summary
    median_error_m: float = 0.0
    p95_error_m: float = 0.0
    max_error_m: float = 0.0
    frac_two_head: float = 0.0
    within_budget: bool = False

    def summarize(self, budget_3sigma_m: float) -> MissionReport:
        e = self.error_m
        self.median_error_m = float(np.median(e))
        self.p95_error_m = float(np.percentile(e, 95))
        self.max_error_m = float(e.max())
        self.frac_two_head = float(np.mean([a and b for a, b in self.heads_fired]))
        self.within_budget = bool(self.p95_error_m <= budget_3sigma_m)
        return self


def _expose(rad: np.ndarray, target_mean: float = 0.4) -> np.ndarray:
    """Auto-exposure: scale radiance so the scene fills the sensor's dynamic range.

    Without this, dark Martian regolith radiance (~0.02) quantizes to a few DN and all texture
    is lost — a real descent camera sets exposure/gain to fill the range."""
    m = float(rad.mean())
    return rad * (target_mean / m) if m > 1e-6 else rad


def _frame(world: SyntheticWorld, xy, alt, frame_hw, *, rot_deg, seed, clean):
    rad = world.render_patch(xy, frame_hw, _SUN, _VIEW)
    if clean:
        return rad  # the prediction the heads compare against (ZNCC is scale-invariant)
    hazed = descent_atmosphere(rad, alt, AtmoParams(tau_total=0.6))
    return render_sensor(
        _expose(hazed),
        SensorParams(read_noise=1.0, vignette=0.05, rot_blur_deg=float(rot_deg)),
        seed=seed,
    ).astype(np.float64) / 255.0


def rehearse(
    *,
    world: SyntheticWorld | None = None,
    traj: DescentTrajectory | None = None,
    frame_hw: int = 96,
    init_offset_m: tuple[float, float] = (25.0, -20.0),
    budget_3sigma_m: float = 30.0,
    seed: int = 0,
) -> MissionReport:
    world = world or make_world(map_hw=320, gsd_m=2.0, n_craters=90, seed=seed)
    # start the descent near the map center so footprints stay on-map
    cx = world.px_to_world(world.dem.shape[1] / 2, world.dem.shape[0] / 2)
    traj = traj or sample_trajectory(start_xy=(cx[0], cx[1]), cfg=TrajectoryConfig(seed=seed))

    catalog = CraterCatalog(world.crater_world_xy)
    gsd = world.gsd_m
    # gate Head B's catalog to ~the frame footprint so detected-crater and catalog-crater
    # local neighborhoods (constellation descriptors) are consistent.
    footprint_m = frame_hw * gsd
    head_a = HeadA(min_corr=0.25)
    head_b = HeadB(
        gate_radius_m=footprint_m * 0.6,
        max_reproj_rms_m=40.0,
        detect_threshold=0.02,  # rely on top-by-score; craters dominate the LoG response
        detect_max=24,
    )

    # initialize the estimator with a good velocity prior (from cruise/IMU) + a position offset
    p0 = traj.position[0]
    v0 = traj.velocity[0]
    mean0 = np.array([p0[0] + init_offset_m[0], p0[1] + init_offset_m[1], p0[2], *v0])
    cov0 = np.diag([40.0**2, 40.0**2, 10.0**2, 4.0, 4.0, 4.0])
    est = Estimator(PhaseAwareEKF(NavState(mean0, cov0, traj.phase[0])))

    T = len(traj)
    true_xy = traj.position[:, :2]
    est_xy = np.zeros((T, 2))
    err = np.zeros(T)
    err3 = np.zeros(T)
    conf = np.zeros(T)
    heads_fired: list[tuple[bool, bool]] = []

    for i in range(T):
        true = traj.position[i]
        alt = float(true[2])
        dt = float(traj.t[1] - traj.t[0]) if T > 1 else 0.5
        est.ekf.set_phase(traj.phase[i])

        # propagate to the prior the heads compare against, then render the reference there
        est.ekf.predict(dt)
        pred = est.ekf.state
        prior = StatePrior(mean=pred.mean.copy(), cov=pred.cov.copy())

        focal = alt / gsd
        pp = (frame_hw / 2.0, frame_hw / 2.0)

        live = _frame(world, true[:2], alt, frame_hw, rot_deg=traj.attitude_rate_deg[i], seed=seed + i, clean=False)
        ref = _frame(world, prior.position()[:2], alt, frame_hw, rot_deg=0.0, seed=0, clean=True)

        fix_a = head_a.fix(live, prior, ReferenceView(ref, gsd))
        fix_b = head_b.fix(live, prior, catalog, focal_px=focal, principal_pt=pp)
        fixes = [f for f in (fix_a, fix_b) if f is not None]

        # gate + fuse (predict already done; pass dt=0 so we don't double-propagate).
        # Texture is reliable here (expect Head A); craters are opportunistic (Head B is a
        # bonus, not strictly expected), so a single-Head-A frame is not penalized.
        terrain = TerrainPrior(crater_density=0.2, texture=1.0)
        out = est.step(fixes, dt=0.0, altimeter=(alt, 1.0), terrain_prior=terrain)

        est_xy[i] = out.position[:2]
        err[i] = float(np.linalg.norm(out.position[:2] - true[:2]))
        eig = np.linalg.eigvalsh(out.covariance[:2, :2])
        err3[i] = float(3.0 * np.sqrt(max(eig.max(), 0.0)))
        conf[i] = out.confidence_calibrated
        heads_fired.append((fix_a is not None, fix_b is not None))

    report = MissionReport(
        t=traj.t, altitude_m=traj.position[:, 2], true_xy=true_xy, est_xy=est_xy,
        error_m=err, error_3sigma_m=err3, confidence=conf, heads_fired=heads_fired,
    )
    return report.summarize(budget_3sigma_m)
