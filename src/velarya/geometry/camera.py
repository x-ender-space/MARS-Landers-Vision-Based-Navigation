"""Pinhole camera with projection Jacobians (used by the direct pose aligner and PnP)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PinholeCamera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_fov(cls, fov_deg: float, width: int, height: int | None = None) -> PinholeCamera:
        """Square-pixel camera with a horizontal field of view ``fov_deg``."""
        height = width if height is None else height
        f = 0.5 * width / np.tan(np.radians(fov_deg) / 2.0)
        return cls(f, f, (width - 1) / 2.0, (height - 1) / 2.0, width, height)

    def scaled(self, s: float) -> PinholeCamera:
        """Camera for an image resized by factor ``s`` (pixel-centre convention preserved)."""
        return PinholeCamera(
            self.fx * s, self.fy * s, (self.cx + 0.5) * s - 0.5, (self.cy + 0.5) * s - 0.5,
            max(1, int(round(self.width * s))), max(1, int(round(self.height * s))),
        )

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def project(self, p_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N,3) camera-frame points -> (N,2) pixels (u=col, v=row) and a (N,) in-front mask."""
        z = p_cam[..., 2]
        ok = z > 1e-6
        zs = np.where(ok, z, 1.0)
        u = self.fx * p_cam[..., 0] / zs + self.cx
        v = self.fy * p_cam[..., 1] / zs + self.cy
        return np.stack([u, v], axis=-1), ok

    def project_jacobian(self, p_cam: np.ndarray) -> np.ndarray:
        """d(u,v)/d(p_cam), shape (N,2,3)."""
        x, y, z = p_cam[..., 0], p_cam[..., 1], np.maximum(p_cam[..., 2], 1e-6)
        J = np.zeros(p_cam.shape[:-1] + (2, 3))
        J[..., 0, 0] = self.fx / z
        J[..., 0, 2] = -self.fx * x / z**2
        J[..., 1, 1] = self.fy / z
        J[..., 1, 2] = -self.fy * y / z**2
        return J

    def rays(self, uv: np.ndarray | None = None) -> np.ndarray:
        """Unit bearing vectors in the camera frame; default = every pixel, shape (H,W,3)."""
        if uv is None:
            vv, uu = np.mgrid[0 : self.height, 0 : self.width].astype(float)
        else:
            uu, vv = uv[..., 0], uv[..., 1]
        d = np.stack([(uu - self.cx) / self.fx, (vv - self.cy) / self.fy, np.ones_like(uu)], axis=-1)
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def in_image(self, uv: np.ndarray, margin: float = 0.0) -> np.ndarray:
        return (
            (uv[..., 0] >= margin) & (uv[..., 0] <= self.width - 1 - margin)
            & (uv[..., 1] >= margin) & (uv[..., 1] <= self.height - 1 - margin)
        )
