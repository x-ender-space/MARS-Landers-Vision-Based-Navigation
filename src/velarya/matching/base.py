"""Matcher interface, registry, and the matcher→metric-fix bridge."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from velarya.geometry.terrain import RenderedView


@dataclass
class Matches:
    uv_live: np.ndarray  # (N,2) pixel coords in the live frame
    uv_ref: np.ndarray  # (N,2) pixel coords in the reference render
    score: np.ndarray  # (N,) matcher confidence (used for ranking only, never as sigma)

    def __len__(self) -> int:
        return len(self.uv_live)


class Matcher(Protocol):
    name: str

    def match(self, live: np.ndarray, ref: np.ndarray, ref_valid: np.ndarray | None = None) -> Matches: ...


_REGISTRY: dict[str, Callable[..., Matcher]] = {}


def register(name: str):
    def deco(factory):
        _REGISTRY[name] = factory
        return factory

    return deco


def get_matcher(name: str, **kw) -> Matcher:
    from velarya.matching import adapters, zncc_matcher  # noqa: F401  (populate registry)

    if name not in _REGISTRY:
        raise KeyError(f"unknown matcher {name!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kw)


def available_matchers() -> dict[str, bool]:
    """Name -> importable here (heavy learned matchers are DGX-only)."""
    import importlib.util

    from velarya.matching import adapters, zncc_matcher  # noqa: F401

    needs = {"sift": "cv2", "loftr": "kornia", "lightglue": "kornia", "roma": "romatch", "fm3": "timm"}
    return {n: (n not in needs or importlib.util.find_spec(needs[n]) is not None) for n in _REGISTRY}


@dataclass
class MatchFix:
    C: np.ndarray
    cov: np.ndarray
    n_matches: int
    n_inliers: int
    sigma_rad: float
    R_wc: np.ndarray | None = None


def match_to_fix(
    matches: Matches,
    ref: RenderedView,
    R_wc_live: np.ndarray,
    *,
    full_pose: bool = False,
    min_inliers: int = 8,
    thresh_px: float = 3.0,
) -> MatchFix | None:
    """Lift 2-D matches to a metric camera-centre fix using the reference's 3-D points.

    With ``full_pose=False`` (default) attitude is taken from the nav state (IMU/star tracker/CK) and
    only the centre is solved (2-point RANSAC); ``full_pose=True`` runs 6-DoF PnP.
    """
    from velarya.matching.pose_solver import position_from_bearings, solve_pnp

    if len(matches) < max(min_inliers, 2):
        return None
    cam = ref.camera
    rc = np.clip(np.round(matches.uv_ref).astype(int), 0, [cam.width - 1, cam.height - 1])
    ok = ref.valid[rc[:, 1], rc[:, 0]]
    if ok.sum() < min_inliers:
        return None
    X = ref.points[rc[ok, 1], rc[ok, 0]]
    uv = matches.uv_live[ok]
    if full_pose:
        sol = solve_pnp(X, uv, cam, thresh_px=thresh_px)
        if sol is None or sol.inliers.sum() < min_inliers:
            return None
        return MatchFix(sol.C, sol.cov6[3:, 3:], int(ok.sum()), int(sol.inliers.sum()), sol.sigma_px / cam.fx, sol.R_wc)
    b = cam.rays(uv) @ R_wc_live.T
    sol = position_from_bearings(X, b, thresh_rad=thresh_px / cam.fx, sigma_px_rad=1.0 / cam.fx)
    if sol is None or sol.inliers.sum() < min_inliers:
        return None
    return MatchFix(sol.C, sol.cov, int(ok.sum()), int(sol.inliers.sum()), sol.sigma_rad)
