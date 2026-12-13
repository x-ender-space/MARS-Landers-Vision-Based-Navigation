"""Attitude determination — standalone solvers + sensor models for the aided INS.

For *pointing* a lander at a target you need attitude, which position-only aiding leaves weakly
observable (the INS covariance blows up in yaw — see `estimator/ins`). Two independent aids, usable
alone or together:
  * `triad`: deterministic two-vector attitude (e.g. sun + a star / nadir), no filter needed.
  * Sensor measurement models (`SunSensor`, `StarTracker`) that feed `ErrorStateINS.update_sun` /
    `update_attitude` to make attitude (incl. yaw) observable.
Quaternion convention matches `estimator.ins`: wxyz, body->nav.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from velarya.estimator.ins import quat_mult, quat_to_rot


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> wxyz quaternion (body->nav)."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = np.sqrt(1.0 - R[0, 0] + R[1, 1] - R[2, 2]) * 2
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 - R[0, 0] - R[1, 1] + R[2, 2]) * 2
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / (np.linalg.norm(q) + 1e-12)


def triad(v1_body: np.ndarray, v2_body: np.ndarray, v1_nav: np.ndarray, v2_nav: np.ndarray) -> np.ndarray:
    """TRIAD deterministic attitude from two non-parallel vectors known in body and nav frames.

    ``v1`` is the more accurate reference (built exactly into the triad). Returns a body->nav quaternion.
    """
    def frame(a, b):
        t1 = a / (np.linalg.norm(a) + 1e-12)
        t2 = np.cross(t1, b)
        t2 /= (np.linalg.norm(t2) + 1e-12)
        t3 = np.cross(t1, t2)
        return np.column_stack([t1, t2, t3])
    Bb = frame(v1_body, v2_body)
    Bn = frame(v1_nav, v2_nav)
    R = Bn @ Bb.T                       # body->nav
    return rot_to_quat(R)


@dataclass
class SunSensor:
    """Sun-sensor model: measures the sun unit-vector in the body frame with angular noise ``sigma``."""
    sigma_rad: float = np.radians(0.1)

    def measure(self, q_true: np.ndarray, sun_nav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        s_body = quat_to_rot(q_true).T @ (sun_nav / (np.linalg.norm(sun_nav) + 1e-12))
        s_body = s_body + rng.normal(0, self.sigma_rad, 3)
        return s_body / (np.linalg.norm(s_body) + 1e-12)


@dataclass
class StarTracker:
    """Star-tracker model: measures the full body->nav quaternion with small-angle noise ``sigma``."""
    sigma_rad: float = np.radians(0.01)

    def measure(self, q_true: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        dth = rng.normal(0, self.sigma_rad, 3)
        ang = np.linalg.norm(dth)
        dq = np.array([1.0, *(0.5 * dth)]) if ang < 1e-9 else np.array([np.cos(ang / 2), *(np.sin(ang / 2) * dth / ang)])
        q = quat_mult(q_true, dq)
        return q / (np.linalg.norm(q) + 1e-12)
