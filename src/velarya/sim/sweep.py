"""Robustness sweeps — map where the stack breaks, on CPU, before real data.

Runs the mission rehearsal across regimes (haze, initial-offset, sensor noise, crater density)
and records localization error, budget compliance, and per-head fire rates. This tells us which
regimes real data must cover and confirms the stack *degrades gracefully* (the gate coasts
rather than shipping a wrong fix) instead of diverging.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from velarya.sim.mission import rehearse
from velarya.sim.world import make_world


@dataclass
class SweepPoint:
    param: str
    value: float
    median_error_m: float
    p95_error_m: float
    within_budget: bool
    frac_two_head: float
    mean_confidence: float


@dataclass
class SweepReport:
    points: list[SweepPoint] = field(default_factory=list)

    def by_param(self, param: str) -> list[SweepPoint]:
        return [p for p in self.points if p.param == param]

    def add(self, p: SweepPoint) -> None:
        self.points.append(p)


def _run(param: str, value: float, *, budget_3sigma_m: float, seed: int, **kw) -> SweepPoint:
    r = rehearse(seed=seed, budget_3sigma_m=budget_3sigma_m, **kw)
    return SweepPoint(
        param=param,
        value=value,
        median_error_m=r.median_error_m,
        p95_error_m=r.p95_error_m,
        within_budget=r.within_budget,
        frac_two_head=r.frac_two_head,
        mean_confidence=float(r.confidence.mean()),
    )


def sweep_initial_offset(
    offsets_m=(10.0, 30.0, 60.0, 120.0), *, budget_3sigma_m: float = 30.0, seed: int = 0
) -> SweepReport:
    """Larger prior uncertainty: does Head A still lock, or does the gate coast?"""
    rep = SweepReport()
    for d in offsets_m:
        rep.add(_run("init_offset_m", d, budget_3sigma_m=budget_3sigma_m, seed=seed,
                     init_offset_m=(d, 0.0)))
    return rep


def sweep_crater_density(
    counts=(20, 60, 120, 200), *, budget_3sigma_m: float = 30.0, seed: int = 0
) -> SweepReport:
    """Sparse -> dense craters: how often does Head B fire and fuse?"""
    rep = SweepReport()
    for n in counts:
        world = make_world(map_hw=320, gsd_m=2.0, n_craters=n, seed=seed)
        rep.add(_run("n_craters", float(n), budget_3sigma_m=budget_3sigma_m, seed=seed,
                     world=world))
    return rep
