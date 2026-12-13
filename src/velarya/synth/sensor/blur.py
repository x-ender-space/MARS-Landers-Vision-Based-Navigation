"""Motion, rotational, and rolling-shutter blur (companion spec §6).

For LCAM's ~150 us exposure, translational motion blur is modest during parachute descent,
but parachute oscillation makes ROTATIONAL blur the dominant term — so it is modeled, not
neglected. Pure numpy/scipy so it runs on the laptop.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve, rotate


def _line_kernel(length_px: float, angle_deg: float) -> np.ndarray:
    k = max(int(round(length_px)), 1)
    kernel = np.zeros((k, k), dtype=np.float64)
    kernel[k // 2, :] = 1.0 / k
    if angle_deg != 0.0:
        kernel = rotate(kernel, angle_deg, reshape=False, order=1)
        s = kernel.sum()
        if s > 0:
            kernel /= s
    return kernel


def motion_blur(img: np.ndarray, velocity_px: float, angle_deg: float = 0.0) -> np.ndarray:
    """Linear blur from translation during exposure (length in pixels)."""
    if velocity_px < 1.0:
        return img
    kernel = _line_kernel(velocity_px, angle_deg)
    return _apply_kernel(img, kernel)


def rotational_blur(img: np.ndarray, rot_deg: float, n_steps: int = 8) -> np.ndarray:
    """Approximate rotational blur by averaging small incremental rotations about center."""
    if abs(rot_deg) < 1e-3:
        return img
    angles = np.linspace(-rot_deg / 2, rot_deg / 2, n_steps)
    acc = np.zeros_like(img, dtype=np.float64)
    for a in angles:
        acc += rotate(img, a, reshape=False, order=1, mode="nearest")
    return (acc / n_steps).astype(img.dtype)


def rolling_shutter(img: np.ndarray, skew_px: float) -> np.ndarray:
    """Row-dependent horizontal shift to mimic rolling-shutter skew under fast motion."""
    if abs(skew_px) < 1e-3:
        return img
    h = img.shape[0]
    out = np.empty_like(img)
    shifts = np.linspace(0, skew_px, h)
    for r in range(h):
        out[r] = np.roll(img[r], int(round(shifts[r])), axis=0)
    return out


def _apply_kernel(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return np.stack(
            [convolve(img[..., c], kernel, mode="nearest") for c in range(img.shape[-1])],
            axis=-1,
        )
    return convolve(img, kernel, mode="nearest")
