"""Guidance / divert — turn the nav state into a maneuver to the target (standalone).

Navigation says *where you are*; guidance says *what to do* to land on the aimpoint:
  * `zem_zev_accel`: optimal (min-effort) commanded acceleration to reach a target position with zero
    velocity at time-to-go (the classic ZEM/ZEV powered-descent law).
  * `landing_ellipse` / `target_miss`: the georeferenced accuracy budget from the nav covariance.
  * `choose_aimpoint`: HDA-aware retargeting — the target if it is safe and reachable, else the nearest
    safe reachable site (consumes `landing.hazard` output). Composes HDA + guidance; each usable alone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def zem_zev_accel(
    pos: np.ndarray, vel: np.ndarray, target: np.ndarray, tgo: float, g_nav: np.ndarray,
    *, final_vel: np.ndarray | None = None,
) -> np.ndarray:
    """Min-effort commanded acceleration to hit ``target`` with ``final_vel`` (default 0) at ``tgo``.

    ZEM/ZEV: a_cmd = 6/tgo^2 * ZEM - 2/tgo * ZEV, with ZEM/ZEV the zero-effort miss/velocity under
    gravity. This is the standard soft-landing powered-descent guidance.
    """
    tgo = max(float(tgo), 1e-3)
    vf = np.zeros(3) if final_vel is None else np.asarray(final_vel, float)
    zem = np.asarray(target, float) - (np.asarray(pos, float) + np.asarray(vel, float) * tgo + 0.5 * g_nav * tgo**2)
    zev = vf - (np.asarray(vel, float) + g_nav * tgo)
    return (6.0 / tgo**2) * zem - (2.0 / tgo) * zev


def landing_ellipse(cov_xy: np.ndarray, n_sigma: float = 3.0) -> tuple[float, float, float]:
    """(semi-major m, semi-minor m, major-axis bearing deg) of the n-sigma landing ellipse."""
    w, V = np.linalg.eigh(np.asarray(cov_xy, float)[:2, :2])
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    axes = n_sigma * np.sqrt(np.clip(w, 0.0, None))
    ang = float(np.degrees(np.arctan2(V[1, 0], V[0, 0])))
    return float(axes[0]), float(axes[1]), ang


def target_miss(pos: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """Horizontal miss vector (m, East/North) and its magnitude."""
    d = np.asarray(target, float)[:2] - np.asarray(pos, float)[:2]
    return d, float(np.linalg.norm(d))


def reachable_radius(tgo: float, a_lateral_max: float) -> float:
    """Rough horizontal divert radius achievable in ``tgo`` with lateral accel budget ``a_lateral_max``."""
    return 0.5 * a_lateral_max * max(float(tgo), 0.0) ** 2


@dataclass
class Aimpoint:
    xy: np.ndarray
    diverted: bool
    reachable: bool


def choose_aimpoint(
    target_xy: np.ndarray, safe_sites_xy: list[np.ndarray], pos_xy: np.ndarray,
    tgo: float, a_lateral_max: float, *, target_is_safe: bool,
) -> Aimpoint:
    """HDA-aware aimpoint: keep the target if it is safe; else divert to the nearest safe *reachable* site."""
    target_xy = np.asarray(target_xy, float)[:2]
    if target_is_safe:
        return Aimpoint(target_xy, diverted=False, reachable=True)
    reach = reachable_radius(tgo, a_lateral_max)
    pos_xy = np.asarray(pos_xy, float)[:2]
    cand = [np.asarray(s, float)[:2] for s in safe_sites_xy
            if np.linalg.norm(np.asarray(s, float)[:2] - pos_xy) <= reach]
    if not cand:
        # no safe site reachable: hold target, flag unreachable (caller may abort/extend burn)
        return Aimpoint(target_xy, diverted=False, reachable=False)
    best = min(cand, key=lambda s: np.linalg.norm(s - target_xy))
    return Aimpoint(best, diverted=True, reachable=True)
