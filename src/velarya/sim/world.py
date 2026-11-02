"""A synthetic Mars world: DTM + albedo (with planted craters) + a crater catalog.

Fixed-GSD map the rehearsal crops camera footprints from. The albedo carries low-frequency
terrain texture (for Head A's render-and-compare) plus planted circular craters at known world
positions (for Head B's catalog/PnP). Pure numpy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from velarya.synth.photometry.hapke import HapkeParams
from velarya.synth.render.renderer import FakeRenderer, RenderTarget


@dataclass
class SyntheticWorld:
    dem: np.ndarray  # (H, W) meters
    albedo: np.ndarray  # (H, W) single-scattering albedo w in (0,1)
    gsd_m: float
    origin_xy: tuple[float, float]  # world meters at pixel (0,0)
    crater_world_xy: np.ndarray  # (M, 2) world meters

    def world_to_px(self, xy: np.ndarray) -> np.ndarray:
        ox, oy = self.origin_xy
        return np.array([(xy[0] - ox) / self.gsd_m, (xy[1] - oy) / self.gsd_m])

    def px_to_world(self, col: float, row: float) -> np.ndarray:
        ox, oy = self.origin_xy
        return np.array([ox + col * self.gsd_m, oy + row * self.gsd_m])

    def render_patch(
        self,
        center_xy: np.ndarray,
        frame_hw: int,
        sun_dir: np.ndarray,
        view_dir: np.ndarray,
        *,
        hapke: HapkeParams | None = None,
    ) -> np.ndarray:
        """Render a frame_hw x frame_hw radiance patch centered at a ground position."""
        hapke = hapke or HapkeParams()
        c = self.world_to_px(center_xy)
        col, row = int(round(c[0])), int(round(c[1]))
        half = frame_hw // 2
        r0, c0 = row - half, col - half
        dem = _crop(self.dem, r0, c0, frame_hw)
        alb = _crop(self.albedo, r0, c0, frame_hw)
        view = FakeRenderer().render(
            dem, alb, self.gsd_m, RenderTarget(sun_dir, view_dir, hapke)
        )
        return view.radiance


def _crop(arr: np.ndarray, r0: int, c0: int, size: int) -> np.ndarray:
    """Crop with edge padding so off-map requests still return a full window."""
    h, w = arr.shape
    out = np.zeros((size, size), dtype=arr.dtype)
    for i in range(size):
        rr = min(max(r0 + i, 0), h - 1)
        for_row = arr[rr]
        cc = np.clip(np.arange(c0, c0 + size), 0, w - 1)
        out[i] = for_row[cc]
    return out


def make_world(
    *, map_hw: int = 256, gsd_m: float = 2.0, n_craters: int = 40, seed: int = 0
) -> SyntheticWorld:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:map_hw, 0:map_hw].astype(np.float32)

    # smooth DEM (low-frequency relief). A real DTM is decimeter-smooth; the noise term is
    # low-pass filtered so it does not create spurious per-pixel self-shadowing (which would
    # otherwise blacken crater pixels and defeat detection). Gentle relief so crater blobs
    # dominate the LoG detector while Head A still gets topographic shading to correlate on.
    relief = np.sin(2 * np.pi * xx / map_hw) * np.cos(2 * np.pi * yy / map_hw)
    bumps = _smooth(rng.normal(size=(map_hw, map_hw)), 13)
    dem = 6.0 * relief + 3.0 * (bumps / (bumps.std() + 1e-6))

    # albedo: mid value + mild low-frequency texture (kept modest so planted craters dominate
    # the blob detector; DEM shading still gives Head A plenty of structure).
    tex = rng.normal(size=(map_hw, map_hw))
    tex = _smooth(tex, 5)
    albedo = np.clip(0.5 + 0.07 * (tex / (tex.std() + 1e-6)), 0.3, 0.7).astype(np.float32)

    # plant craters: crisp, high-contrast, well-separated dimples at known positions so the
    # weight-free LoG detector (stand-in for the learned Head-B detector) finds them cleanly.
    margin = 20
    centers = _poisson_disk(rng, map_hw, margin, n_craters, min_sep=14.0)
    for cx, cy in centers:
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        albedo -= 0.45 * np.exp(-r2 / (2 * 3.0**2))
    albedo = np.clip(albedo, 0.03, 0.97)

    origin_xy = (0.0, 0.0)
    crater_world = np.array(
        [[cx * gsd_m + origin_xy[0], cy * gsd_m + origin_xy[1]] for cx, cy in centers]
    )
    return SyntheticWorld(
        dem=dem, albedo=albedo, gsd_m=gsd_m, origin_xy=origin_xy, crater_world_xy=crater_world
    )


def _poisson_disk(rng, map_hw: int, margin: float, n: int, min_sep: float) -> np.ndarray:
    """Sample up to n well-separated points (rejection sampling) for crisp, non-overlapping craters."""
    pts: list[np.ndarray] = []
    tries = 0
    while len(pts) < n and tries < n * 50:
        p = rng.uniform(margin, map_hw - margin, size=2)
        if all(np.linalg.norm(p - q) >= min_sep for q in pts):
            pts.append(p)
        tries += 1
    return np.array(pts)


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    pad = k // 2
    xp = np.pad(x, pad, mode="reflect")
    out = np.zeros_like(x)
    for i in range(k):
        for j in range(k):
            out += xp[i : i + x.shape[0], j : j + x.shape[1]]
    return out / (k * k)
