"""Velocimetry — velocity measurements for the aided INS (standalone, reuses the Head-A ZNCC align).

Two independent velocity sources, either usable alone:
  * `optical_flow_velocity`: horizontal velocity from the image shift between two consecutive nadir
    descent frames (reuses `head_a.render_compare.align_translation`), scaled by GSD/dt.
  * `doppler_velocity`: full 3-D velocity from a multi-beam Doppler radar (line-of-sight rates -> LS).
Both return `(velocity, covariance)` ready for `ErrorStateINS.update_velocity`. Velocimetry is what
carries the terminal phase where absolute map-matching is weak.
"""
from __future__ import annotations

import numpy as np

from velarya.head_a.render_compare import align_translation


def optical_flow_velocity(
    frame_prev: np.ndarray, frame_cur: np.ndarray, dt: float, gsd: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal velocity (m/s, nav East/North) from two consecutive nadir frames.

    A ground feature shifts opposite to the vehicle motion between frames; we cross-correlate and
    convert the image shift to metric velocity. Image y is down (North = -v), so the North component
    negates the y shift. Returns ``(v_en[2], cov2x2)``.
    """
    a = align_translation(np.asarray(frame_cur, float), np.asarray(frame_prev, float))
    # image shift of cur relative to prev; vehicle velocity is opposite, scaled to metres/second
    v_e = -a.shift_xy_px[0] * gsd / dt
    v_n = a.shift_xy_px[1] * gsd / dt            # y-flip: image-down = South
    cov = a.cov_px[:2, :2] * (gsd / dt) ** 2
    return np.array([v_e, v_n]), cov


def doppler_velocity(
    los_rates: np.ndarray, beam_dirs: np.ndarray, sigma_ms: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Full 3-D velocity (m/s) from a multi-beam Doppler radar velocimeter.

    Each beam measures the projection of the velocity onto its unit direction (``los_rate = dir . v``);
    with >=3 non-coplanar beams the 3-D velocity is a least-squares solve. Returns ``(v3, cov3x3)``.
    """
    A = np.asarray(beam_dirs, float)
    b = np.asarray(los_rates, float)
    if A.shape[0] < 3:
        raise ValueError("need >=3 beams for 3-D velocity")
    v, *_ = np.linalg.lstsq(A, b, rcond=None)
    cov = sigma_ms**2 * np.linalg.inv(A.T @ A)
    return v, cov


def descent_doppler_beams(tilt_deg: float = 25.0) -> np.ndarray:
    """A canonical 4-beam 'Janus' Doppler configuration (unit directions), for use with the model."""
    t = np.radians(tilt_deg)
    az = np.radians([45, 135, 225, 315])
    return np.array([[np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), -np.cos(t)] for a in az])
