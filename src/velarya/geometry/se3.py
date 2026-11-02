"""Minimal SO(3) helpers (Rodrigues exp/log, axis rotations, look-at)."""

from __future__ import annotations

import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def exp_so3(w: np.ndarray) -> np.ndarray:
    """Rotation vector -> rotation matrix (Rodrigues)."""
    w = np.asarray(w, float)
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3) + skew(w)
    k = skew(w / th)
    return np.eye(3) + np.sin(th) * k + (1.0 - np.cos(th)) * (k @ k)


def log_so3(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector."""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = float(np.arccos(c))
    if th < 1e-9:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    if np.pi - th < 1e-6:  # near pi: recover axis from the symmetric part
        A = (R + np.eye(3)) / 2.0
        ax = np.sqrt(np.clip(np.diag(A), 0, None))
        i = int(np.argmax(ax))
        ax = A[:, i] / max(ax[i], 1e-12)
        return th * ax / np.linalg.norm(ax)
    return th / (2.0 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def nadir_rotation(yaw: float = 0.0) -> np.ndarray:
    """R_wc for a camera looking straight down (+z_cam = -Up), image 'up' = North rotated by ``yaw``.

    At yaw=0: x_cam = East, y_cam = South (image rows grow southward), z_cam = Down.
    """
    R0 = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])  # columns = cam axes in world
    return rot_z(yaw) @ R0


def look_at(C: np.ndarray, target: np.ndarray, up_hint: np.ndarray | None = None) -> np.ndarray:
    """R_wc for a camera at C looking at ``target`` (OpenCV axes)."""
    z = np.asarray(target, float) - np.asarray(C, float)
    z /= np.linalg.norm(z)
    up = np.array([0.0, 1.0, 0.0]) if up_hint is None else np.asarray(up_hint, float)
    if abs(float(z @ up)) > 0.99:
        up = np.array([1.0, 0.0, 0.0])
    x = np.cross(z, up)  # right  (y_cam points down => x = z × up... chosen so y = z × x ~ -up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)
