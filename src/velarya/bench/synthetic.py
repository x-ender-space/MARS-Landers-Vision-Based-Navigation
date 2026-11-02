"""Synthetic benchmark sequences (laptop). Exercises the exact real-benchmark code path.

These are NOT evidence of real-frame accuracy (``is_real=False``): the "live" frames are rendered from
the same terrain as the reference. To at least stress appearance robustness, the live renderer applies
an *appearance gap* — a different sun (shading), gain/gamma, haze, blur, sensor noise and an albedo
perturbation the map does not contain — plus optional unmodelled camera errors (FOV, mount, image
rotation) that the calibration step must recover.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from velarya.bench.dataset import BenchFrame, BenchSequence
from velarya.geometry.camera import PinholeCamera
from velarya.geometry.se3 import exp_so3, nadir_rotation, rot_x
from velarya.geometry.terrain import TerrainMap, render_view


def make_terrain(n: int = 1400, gsd: float = 2.0, relief_m: float = 150.0, seed: int = 0) -> TerrainMap:
    rng = np.random.default_rng(seed)
    alb = sum(gaussian_filter(rng.normal(size=(n, n)), s) * s for s in (1, 3, 8, 24))
    alb = (alb - alb.min()) / (alb.max() - alb.min())
    dem = gaussian_filter(rng.normal(size=(n, n)), 25)
    dem = dem / (np.abs(dem).max() + 1e-9) * relief_m
    # craters: bowls with raised rims (structure for both albedo-shading and geometry)
    yy, xx = np.mgrid[0:n, 0:n]
    for _ in range(120):
        cy, cx = rng.uniform(0, n, 2)
        r = rng.uniform(4, 40)
        d = np.hypot(yy - cy, xx - cx) / r
        bowl = np.where(d < 1, -(1 - d**2), 0.0) + np.where((d >= 1) & (d < 1.5), 0.3 * np.exp(-((d - 1.1) / 0.15) ** 2), 0)
        dem += bowl * r * gsd * 0.25
    return TerrainMap(alb, dem, -n * gsd / 2, n * gsd / 2, gsd)


@dataclass
class AppearanceGap:
    gain: float = 0.8
    offset: float = 0.08
    gamma: float = 1.2
    haze: float = 0.1
    blur_px: float = 0.7
    noise: float = 0.01
    sun_live: tuple[float, float, float] = (0.5, 0.3, 0.81)  # different from the map's (ortho has none)
    shade_weight: float = 0.5
    albedo_perturb: float = 0.05


def _appearance(img: np.ndarray, shaded: np.ndarray, gap: AppearanceGap, rng) -> np.ndarray:
    a = np.nan_to_num(img, nan=float(np.nanmean(img)))
    s = np.nan_to_num(shaded, nan=float(np.nanmean(shaded)))
    a = (1 - gap.shade_weight) * a + gap.shade_weight * s
    a = a + gap.albedo_perturb * gaussian_filter(rng.normal(size=a.shape), 6) * 4
    a = np.clip(a, 1e-4, None) ** gap.gamma
    a = gap.gain * a + gap.offset + gap.haze * a.mean()
    if gap.blur_px > 0:
        a = gaussian_filter(a, gap.blur_px)
    return (a + rng.normal(0, gap.noise, a.shape)).astype(np.float32)


def make_sequence(
    *,
    n_frames: int = 12,
    width: int = 192,
    fov_deg: float = 60.0,
    alt_range: tuple[float, float] = (1500.0, 400.0),
    tilt_deg: float = 15.0,
    gap: AppearanceGap | None = None,
    true_fov_deg: float | None = None,
    mount_err_rad: np.ndarray | None = None,
    image_rot90: int = 0,
    terrain: TerrainMap | None = None,
    seed: int = 0,
) -> BenchSequence:
    """A straight descent over synthetic terrain.

    ``true_fov_deg``/``mount_err_rad``/``image_rot90`` inject camera-model errors the nominal camera
    (``fov_deg``, identity mount, upright image) does not know — what calibration must recover.
    """
    rng = np.random.default_rng(seed)
    T = terrain or make_terrain(seed=seed)
    gap = gap or AppearanceGap()
    cam_nom = PinholeCamera.from_fov(fov_deg, width)
    cam_true = PinholeCamera.from_fov(true_fov_deg or fov_deg, width)
    mount = exp_so3(np.zeros(3) if mount_err_rad is None else np.asarray(mount_err_rad, float))
    alts = np.linspace(alt_range[0], alt_range[1], n_frames)
    frames = []
    for i, alt in enumerate(alts):
        C = np.array([rng.uniform(-300, 300), rng.uniform(-300, 300), alt])
        R_nav = nadir_rotation(rng.uniform(0, 2 * np.pi)) @ rot_x(np.radians(rng.uniform(0, tilt_deg)))
        R_true = R_nav @ mount
        img = render_view(T, cam_true, R_true, C).image
        sh = render_view(T, cam_true, R_true, C, shading=np.asarray(gap.sun_live) / np.linalg.norm(gap.sun_live)).image
        live = _appearance(img, sh, gap, rng)
        live = np.rot90(live, image_rot90)
        gz = float(T.height(np.array(C[0]), np.array(C[1])))
        frames.append(BenchFrame(t=float(i), image=live, C_true=C, R_wc_true=R_true, R_wc_nav=R_nav, ground_z=gz,
                                 meta={"index": i}))
    return BenchSequence(f"synthetic_s{seed}", frames, T, cam_nom, is_real=False,
                         meta={"true_fov": true_fov_deg or fov_deg, "image_rot90": image_rot90})
