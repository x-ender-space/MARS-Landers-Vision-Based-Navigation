"""Synthetic mission rehearsal — fly the whole stack on CPU, no data (plan verification).

Generates a phase-aware descent trajectory over a synthetic Mars world (DTM + albedo + a
crater catalog), renders frames through the photometry pipeline, runs the full runtime loop
(FM-shaped heads -> gross-error gate -> estimator), and reports localization error vs the EDL
budget. This is the end-to-end de-risk that needs no DGX: it exercises every seam and previews
the acceptance criteria (TRN §3, §12).
"""

from velarya.sim.mission import MissionReport, rehearse
from velarya.sim.sweep import SweepReport, sweep_crater_density, sweep_initial_offset
from velarya.sim.trajectory import DescentTrajectory, TrajectoryConfig, sample_trajectory
from velarya.sim.world import SyntheticWorld, make_world

__all__ = [
    "DescentTrajectory",
    "TrajectoryConfig",
    "sample_trajectory",
    "SyntheticWorld",
    "make_world",
    "MissionReport",
    "SweepReport",
    "sweep_initial_offset",
    "sweep_crater_density",
    "rehearse",
]
