"""Camera intrinsics + lens distortion (companion spec §6).

Intrinsics/distortion are pulled from instrument kernels/PDS labels at build time, never
hardcoded from memory (see velarya.synth.kernels). Distortion is the Brown-Conrady model;
undistortion must be applied identically at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class CameraSpec:
    focal_px: float
    principal_pt: tuple[float, float]
    fov_deg: float
    distortion: tuple[float, float, float, float, float]  # (k1,k2,p1,p2,k3)
    detector: Literal["bayer", "panchromatic"] = "panchromatic"
    exposure_us: float = 150.0
    rolling_shutter_us: float | None = None


def apply_distortion(img: np.ndarray, cam: CameraSpec) -> np.ndarray:
    """Resample ``img`` through the camera's radial/tangential distortion (Brown-Conrady).

    Pure-numpy bilinear remap so it runs on the laptop. For a real instrument the same
    coefficients are used to undistort live frames at runtime.
    """
    h, w = img.shape[:2]
    k1, k2, p1, p2, k3 = cam.distortion
    cx, cy = cam.principal_pt
    f = cam.focal_px

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    x = (xx - cx) / f
    y = (yy - cy) / f
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    x_d = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    y_d = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    map_x = x_d * f + cx
    map_y = y_d * f + cy
    return _bilinear_sample(img, map_x, map_y)


def _bilinear_sample(img: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x0 = np.floor(mx).astype(int)
    y0 = np.floor(my).astype(int)
    x1, y1 = x0 + 1, y0 + 1
    wx = mx - x0
    wy = my - y0
    x0c, x1c = np.clip(x0, 0, w - 1), np.clip(x1, 0, w - 1)
    y0c, y1c = np.clip(y0, 0, h - 1), np.clip(y1, 0, h - 1)

    if img.ndim == 3:  # broadcast weights over the channel axis
        wx, wy = wx[..., None], wy[..., None]
    top = img[y0c, x0c] * (1 - wx) + img[y0c, x1c] * wx
    bot = img[y1c, x0c] * (1 - wx) + img[y1c, x1c] * wx
    return top * (1 - wy) + bot * wy
