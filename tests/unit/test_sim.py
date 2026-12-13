from __future__ import annotations

import numpy as np

from velarya.estimator.state import Phase
from velarya.sim.mission import rehearse
from velarya.sim.trajectory import TrajectoryConfig, sample_trajectory
from velarya.sim.world import make_world


def test_trajectory_phases_and_descent():
    traj = sample_trajectory(cfg=TrajectoryConfig(seed=0))
    assert traj.position[0, 2] > traj.position[-1, 2]  # descends
    assert traj.phase[0] == Phase.PARACHUTE
    assert traj.phase[-1] == Phase.TERMINAL
    # parachute oscillation -> larger attitude rate early than late
    assert traj.attitude_rate_deg[: len(traj) // 4].mean() > traj.attitude_rate_deg[-len(traj) // 4 :].mean()


def test_world_render_patch_shape_and_crater_catalog():
    world = make_world(map_hw=128, gsd_m=2.0, n_craters=30, seed=1)
    sun = np.array([0.5, 0.0, 0.866])
    view = np.array([0.0, 0.0, 1.0])
    patch = world.render_patch(np.array([100.0, 100.0]), 64, sun, view)
    assert patch.shape == (64, 64)
    # poisson-disk sampling returns up to n_craters well-separated craters
    assert world.crater_world_xy.shape[1] == 2
    assert 0 < len(world.crater_world_xy) <= 30


def test_rehearsal_localizes_within_budget():
    report = rehearse(seed=0, budget_3sigma_m=30.0)
    # the full stack converges from the initial ~32 m offset and stays within the EDL budget
    assert report.median_error_m < 5.0
    assert report.max_error_m < 30.0  # every frame within budget
    assert report.within_budget
    # the big initial offset is pulled in within the first couple of frames
    assert report.error_m[2:].max() < report.error_m[0] + 10.0
    # at least some frames fuse both heads (crater nav is intermittent but present)
    assert report.frac_two_head > 0.0


def test_rehearsal_confidence_tracks_fixes():
    report = rehearse(seed=1, budget_3sigma_m=30.0)
    # confidence is calibrated to confirmations; mostly high/medium when heads fire
    assert report.confidence.mean() > 0.5
