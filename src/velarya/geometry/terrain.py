"""Georeferenced terrain (ortho + DEM) and camera-frame view synthesis by ray casting.

This is the piece the v1 real-frame validation was missing: v1 compared the real (oblique, rolled)
descent frame against a north-up *nadir* ortho crop with a pure 2-D translation search. Here the
reference is rendered **in the camera's own frame** at a hypothesised 6-DoF pose — every pixel's ray
is intersected with the DEM and the ortho is sampled there — so the live frame and the reference
differ only by the pose error, and every reference pixel carries its 3-D world point (needed by the
direct pose aligner and by matcher→PnP).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from velarya.geometry.camera import PinholeCamera


@dataclass
class TerrainMap:
    """Co-registered ortho image + DEM on one north-up grid.

    Pixel (row, col) centre is at world x = x0 + col*gsd, y = y0 - row*gsd (rows grow southward).
    """

    ortho: np.ndarray  # (H,W) float radiance/albedo
    dem: np.ndarray  # (H,W) heights (m, world z)
    x0: float
    y0: float
    gsd: float

    def __post_init__(self) -> None:
        if self.ortho.shape != self.dem.shape:
            raise ValueError("ortho and dem must share a grid")
        self.ortho = np.asarray(self.ortho, np.float32)
        self.dem = np.asarray(self.dem, np.float32)

    @property
    def shape(self) -> tuple[int, int]:
        return self.ortho.shape  # type: ignore[return-value]

    def world_to_rc(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (self.y0 - y) / self.gsd, (x - self.x0) / self.gsd

    def rc_to_world(self, r: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.x0 + c * self.gsd, self.y0 - r * self.gsd

    def inside(self, x: np.ndarray, y: np.ndarray, margin_px: float = 1.0) -> np.ndarray:
        r, c = self.world_to_rc(x, y)
        H, W = self.shape
        return (r >= margin_px) & (r <= H - 1 - margin_px) & (c >= margin_px) & (c <= W - 1 - margin_px)

    def _sample(self, arr: np.ndarray, x: np.ndarray, y: np.ndarray, order: int = 1) -> np.ndarray:
        r, c = self.world_to_rc(np.asarray(x, float), np.asarray(y, float))
        out = map_coordinates(arr, [r.ravel(), c.ravel()], order=order, mode="nearest")
        return out.reshape(np.shape(x))

    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self._sample(self.dem, x, y)

    def albedo(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self._sample(self.ortho, x, y)

    def crop(self, cx: float, cy: float, half_m: float) -> TerrainMap:
        """Sub-map around (cx, cy) — keeps rendering cheap on huge mosaics."""
        r, c = self.world_to_rc(np.array(cx), np.array(cy))
        hp = int(np.ceil(half_m / self.gsd))
        H, W = self.shape
        r0, r1 = max(0, int(r) - hp), min(H, int(r) + hp + 1)
        c0, c1 = max(0, int(c) - hp), min(W, int(c) + hp + 1)
        if r1 - r0 < 4 or c1 - c0 < 4:
            raise ValueError("crop outside map")
        x0, y0 = self.rc_to_world(np.array(r0, float), np.array(c0, float))
        return TerrainMap(self.ortho[r0:r1, c0:c1], self.dem[r0:r1, c0:c1], float(x0), float(y0), self.gsd)

    def downsample(self, factor: int) -> TerrainMap:
        """Box-average by an integer factor (anti-aliased reference for a high-altitude view)."""
        if factor <= 1:
            return self
        H, W = self.shape
        h, w = H // factor, W // factor
        o = self.ortho[: h * factor, : w * factor].reshape(h, factor, w, factor).mean((1, 3))
        d = self.dem[: h * factor, : w * factor].reshape(h, factor, w, factor).mean((1, 3))
        # new pixel centre (0,0) sits at the centre of the first factor×factor block
        off = (factor - 1) / 2.0
        return TerrainMap(o, d, self.x0 + off * self.gsd, self.y0 - off * self.gsd, self.gsd * factor)


@dataclass
class TerrainPyramid:
    """Several TerrainMaps of decreasing resolution / increasing extent (fine first).

    Descent imaging spans 12 km → 60 m altitude (≈50 m/px → 0.5 m/px); one grid cannot serve both,
    so views pick the finest level whose grid is no finer than the image's ground pixel and that
    still contains the footprint.
    """

    levels: list[TerrainMap]

    def __post_init__(self) -> None:
        self.levels = sorted(self.levels, key=lambda t: t.gsd)

    @property
    def gsd(self) -> float:
        return self.levels[0].gsd

    def height(self, x, y):
        for t in self.levels:
            if np.all(t.inside(np.asarray(x), np.asarray(y))):
                return t.height(x, y)
        return self.levels[-1].height(x, y)

    def select(self, pixel_ground_m: float, cx: float, cy: float, half_m: float) -> TerrainMap:
        fits = [t for t in self.levels
                if t.inside(np.array([cx - half_m, cx + half_m]), np.array([cy - half_m, cy + half_m])).all()]
        pool = fits or [self.levels[-1]]
        ok = [t for t in pool if t.gsd <= max(pixel_ground_m, pool[0].gsd)]
        return ok[-1] if ok else pool[0]

    def crop(self, cx: float, cy: float, half_m: float, pixel_ground_m: float | None = None) -> TerrainMap:
        lvl = self.select(pixel_ground_m if pixel_ground_m is not None else self.gsd, cx, cy, half_m)
        return lvl.crop(cx, cy, half_m)


@dataclass
class RenderedView:
    image: np.ndarray  # (H,W) radiance (NaN where invalid)
    points: np.ndarray  # (H,W,3) world point hit by each pixel ray
    valid: np.ndarray  # (H,W) bool — ray hit the mapped terrain
    camera: PinholeCamera
    R_wc: np.ndarray
    C: np.ndarray

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())


def intersect_terrain(
    terrain: TerrainMap, C: np.ndarray, dirs: np.ndarray, *, iters: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect world rays C + t*d with the heightfield (fixed-point on t, secant-damped).

    Valid for downward-looking rays over moderate relief (descent imaging: km range, ≲100 m relief),
    occlusion ignored. Returns (points (...,3), valid mask).
    """
    d = dirs.reshape(-1, 3)
    dz = d[:, 2]
    down = dz < -1e-3
    h0 = float(np.nanmedian(terrain.dem))
    t = np.where(down, (C[2] - h0) / np.where(down, -dz, 1.0), 0.0)
    for _ in range(iters):
        x = C[0] + t * d[:, 0]
        y = C[1] + t * d[:, 1]
        h = terrain.height(x, y)
        t_new = (C[2] - h) / np.where(down, -dz, 1.0)
        t = np.where(down, 0.5 * t + 0.5 * t_new, t)  # damping keeps oblique rays from oscillating
    x = C[0] + t * d[:, 0]
    y = C[1] + t * d[:, 1]
    z = terrain.height(x, y)
    pts = np.stack([x, y, z], axis=-1)
    resid = np.abs((C[2] + t * dz) - z)
    valid = down & (t > 0) & terrain.inside(x, y) & (resid < max(2.0 * terrain.gsd, 1.0))
    return pts.reshape(dirs.shape), valid.reshape(dirs.shape[:-1])


def render_view(
    terrain: TerrainMap,
    camera: PinholeCamera,
    R_wc: np.ndarray,
    C: np.ndarray,
    *,
    shading: np.ndarray | None = None,
) -> RenderedView:
    """Render what ``camera`` at pose (R_wc, C) sees of ``terrain``.

    ``shading`` optionally gives a sun vector (world, unit, pointing *to* the sun): the ortho is then
    modulated by a Lambert term from the DEM normals (use for shaded-relief references; for real-frame
    matching against an ortho the ortho's own baked shading is usually closer to reality).
    """
    C = np.asarray(C, float)
    # anti-alias: pick a map resolution close to the ground footprint of one image pixel
    rng_m = max(C[2] - float(np.nanmedian(terrain.dem)), 1.0)
    pix_ground = rng_m / camera.fx
    factor = max(1, int(pix_ground / terrain.gsd))
    tmap = terrain.downsample(factor)
    dirs = camera.rays() @ R_wc.T
    pts, valid = intersect_terrain(tmap, C, dirs)
    img = tmap.albedo(pts[..., 0], pts[..., 1])
    if shading is not None:
        gy, gx = np.gradient(tmap.dem, tmap.gsd)
        n = np.stack([-gx, gy, np.ones_like(gx)], axis=-1)  # rows grow southward => +dy flips sign
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        lam = np.clip(n @ np.asarray(shading, float), 0.0, None)
        r, c = tmap.world_to_rc(pts[..., 0], pts[..., 1])
        img = img * map_coordinates(lam, [r.ravel(), c.ravel()], order=1, mode="nearest").reshape(img.shape)
    valid = valid & np.isfinite(img)
    img = np.where(valid, img, np.nan).astype(np.float32)
    return RenderedView(img, pts, valid, camera, np.asarray(R_wc, float), C)
