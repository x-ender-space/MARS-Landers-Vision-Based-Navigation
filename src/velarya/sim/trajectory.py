"""Phase-aware descent trajectory + pose sampler (TRN §7, §10).

A descent goes parachute -> powered -> terminal, each with different dynamics. This generates a
ground-truth trajectory (position + velocity + attitude rates) the rehearsal flies, and exposes
the phase at each step so the estimator can switch process models. Rotational rate (parachute
oscillation) drives the rotational blur that dominates LCAM frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from velarya.estimator.state import Phase


@dataclass
class TrajectoryConfig:
    start_alt_m: float = 4000.0
    end_alt_m: float = 50.0
    descent_rate_mps: float = 60.0  # mean vertical speed
    horizontal_drift_mps: tuple[float, float] = (8.0, -5.0)
    dt: float = 0.5
    parachute_above_m: float = 1500.0  # phase boundaries by altitude
    terminal_below_m: float = 200.0
    osc_amp_deg: float = 6.0  # parachute attitude oscillation amplitude
    osc_period_s: float = 4.0
    seed: int = 0


@dataclass
class DescentTrajectory:
    t: np.ndarray  # (T,)
    position: np.ndarray  # (T, 3) world meters (x, y, altitude)
    velocity: np.ndarray  # (T, 3)
    attitude_rate_deg: np.ndarray  # (T,) magnitude of angular rate (for rotational blur)
    phase: list[Phase] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.t)


def _phase_for(alt: float, cfg: TrajectoryConfig) -> Phase:
    if alt > cfg.parachute_above_m:
        return Phase.PARACHUTE
    if alt < cfg.terminal_below_m:
        return Phase.TERMINAL
    return Phase.POWERED


def sample_trajectory(
    start_xy: tuple[float, float] = (0.0, 0.0), cfg: TrajectoryConfig | None = None
) -> DescentTrajectory:
    """Generate a descent from start_alt to end_alt with drift + parachute oscillation."""
    cfg = cfg or TrajectoryConfig()
    rng = np.random.default_rng(cfg.seed)

    n = int((cfg.start_alt_m - cfg.end_alt_m) / (cfg.descent_rate_mps * cfg.dt)) + 1
    t = np.arange(n) * cfg.dt
    alt = cfg.start_alt_m - cfg.descent_rate_mps * t
    alt = np.clip(alt, cfg.end_alt_m, None)

    vx, vy = cfg.horizontal_drift_mps
    # gentle random walk on top of the mean drift
    jitter = np.cumsum(rng.normal(scale=0.5, size=(n, 2)) * cfg.dt, axis=0)
    x = start_xy[0] + vx * t + jitter[:, 0]
    y = start_xy[1] + vy * t + jitter[:, 1]

    position = np.stack([x, y, alt], axis=1)
    velocity = np.gradient(position, cfg.dt, axis=0)

    phases = [_phase_for(a, cfg) for a in alt]
    # attitude rate: large oscillation under parachute, small under powered/terminal
    osc = cfg.osc_amp_deg * np.sin(2 * np.pi * t / cfg.osc_period_s)
    rate = np.abs(np.gradient(osc, cfg.dt))
    rate = np.array(
        [r if p == Phase.PARACHUTE else r * 0.2 for r, p in zip(rate, phases, strict=True)]
    )

    return DescentTrajectory(
        t=t, position=position, velocity=velocity, attitude_rate_deg=rate, phase=phases
    )
