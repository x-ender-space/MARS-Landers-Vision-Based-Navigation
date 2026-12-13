"""Hazard detection & avoidance (HDA) — modular, each function usable standalone.

Two independent hazard sources, kept separate so either can be used alone:
  * DTM geometry: `slope_map`, `roughness_map` -> `hazard_map` (slope + local roughness).
  * Descent imagery: `image_hazard` (rock edges + shadow darkness), for when no DTM covers the site.
`safe_sites` / `select_landing_site` turn a hazard/unsafe map into ranked landing cells the lander
footprint fits into — the bridge to guidance/divert. Nothing here depends on the rest of the stack.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, uniform_filter


def slope_map(dtm: np.ndarray, gsd: float) -> np.ndarray:
    """Per-cell slope in degrees from a DTM (elevation in metres, ``gsd`` metres/cell)."""
    gy, gx = np.gradient(np.asarray(dtm, float), gsd)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def roughness_map(dtm: np.ndarray, gsd: float, window_m: float = 5.0) -> np.ndarray:
    """Local roughness (metres): RMS residual of elevation after removing the local mean plane."""
    dtm = np.asarray(dtm, float)
    w = max(3, int(round(window_m / gsd)))
    detr = dtm - uniform_filter(dtm, w)
    return np.sqrt(np.clip(uniform_filter(detr * detr, w), 0.0, None))


def hazard_map(
    dtm: np.ndarray, gsd: float, *,
    max_slope_deg: float = 15.0, max_roughness_m: float = 0.30,
    w_slope: float = 0.5, w_rough: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine slope + roughness into a continuous hazard score [0,1] and a binary unsafe mask.

    Returns ``(score, unsafe)``. ``score`` is 0 (safe) .. 1 (worst); ``unsafe`` is score-independent:
    a cell is unsafe if it exceeds *either* limit (slope OR roughness), the conservative choice.
    """
    s = slope_map(dtm, gsd)
    r = roughness_map(dtm, gsd)
    score = np.clip(w_slope * np.clip(s / max_slope_deg, 0, 1) + w_rough * np.clip(r / max_roughness_m, 0, 1), 0, 1)
    unsafe = (s > max_slope_deg) | (r > max_roughness_m)
    return score, unsafe


def clearance_map(unsafe: np.ndarray, gsd: float) -> np.ndarray:
    """Distance (metres) from each cell to the nearest unsafe cell — the hazard-free radius available."""
    return distance_transform_edt(~np.asarray(unsafe, bool)) * gsd


@dataclass
class LandingSite:
    row: int
    col: int
    clearance_m: float          # radius of hazard-free ground around the cell
    dist_to_target_m: float     # distance from the requested target (inf if none)


def safe_sites(
    unsafe: np.ndarray, gsd: float, lander_radius_m: float, *,
    target_rc: tuple[int, int] | None = None, max_sites: int = 25, nms_m: float = 10.0,
) -> list[LandingSite]:
    """Ranked landing cells whose hazard-free clearance ≥ ``lander_radius_m``.

    Ranks by clearance (safest first), or by distance-to-target when ``target_rc`` is given (nearest
    safe site first). Non-max suppression at ``nms_m`` spacing so sites are distinct.
    """
    clear = clearance_map(unsafe, gsd)
    ok = clear >= lander_radius_m
    if not ok.any():
        return []
    # candidate peaks: local maxima of clearance among safe cells
    peaks = (clear == maximum_filter(clear, size=max(3, int(round(nms_m / gsd))))) & ok
    rr, cc = np.where(peaks)
    sites = []
    for r, c in zip(rr, cc, strict=False):
        d = np.hypot((r - target_rc[0]) * gsd, (c - target_rc[1]) * gsd) if target_rc else np.inf
        sites.append(LandingSite(int(r), int(c), float(clear[r, c]), float(d)))
    key = (lambda s: s.dist_to_target_m) if target_rc else (lambda s: -s.clearance_m)
    sites.sort(key=key)
    return sites[:max_sites]


def select_landing_site(
    target_rc: tuple[int, int], unsafe: np.ndarray, gsd: float, lander_radius_m: float,
) -> LandingSite | None:
    """Retargeting: the target cell if it is safe, else the nearest safe site (divert aimpoint)."""
    clear = clearance_map(unsafe, gsd)
    tr, tc = target_rc
    tr = int(np.clip(tr, 0, unsafe.shape[0] - 1))
    tc = int(np.clip(tc, 0, unsafe.shape[1] - 1))
    if clear[tr, tc] >= lander_radius_m:
        return LandingSite(tr, tc, float(clear[tr, tc]), 0.0)
    safe = clear >= lander_radius_m
    if not safe.any():
        return None
    rr, cc = np.where(safe)                       # nearest safe *cell* (minimal divert), not a peak
    d = np.hypot((rr - tr) * gsd, (cc - tc) * gsd)
    i = int(np.argmin(d))
    return LandingSite(int(rr[i]), int(cc[i]), float(clear[rr[i], cc[i]]), float(d[i]))


def image_hazard(image: np.ndarray, *, rock_gain: float = 1.0, shadow_thresh: float = 0.25) -> np.ndarray:
    """Hazard cue [0,1] from a descent image alone (no DTM): rock edges + dark shadows.

    Rocks/boulders show as high local intensity gradient; steep slopes/pits show as shadows (dark).
    A lightweight classical detector for sites the DTM does not cover. ``image`` is float [0,1] or uint8.
    """
    img = np.asarray(image, float)
    if img.max() > 1.5:
        img = img / 255.0
    gy, gx = np.gradient(img)
    edges = np.hypot(gx, gy)
    edges = edges / (np.percentile(edges, 99) + 1e-6)               # rock/edge energy, normalised
    shadow = np.clip((shadow_thresh - img) / (shadow_thresh + 1e-6), 0, 1)  # darker than thresh
    return np.clip(rock_gain * edges + shadow, 0, 1)
