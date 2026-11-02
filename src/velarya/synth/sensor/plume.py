"""Plume / brownout dust for terminal-phase frames (companion spec §6).

Near touchdown a growing semi-transparent particulate layer occludes the lower frames. This
is when vision typically degrades and the system must fall back to IMU/altimeter — so we
train for it rather than pretending frames stay clean to the ground.
"""

from __future__ import annotations

import numpy as np


def apply_plume(
    img: np.ndarray,
    density: float,
    *,
    color: float | tuple[float, ...] = 0.6,
    seed: int = 0,
    from_bottom: bool = True,
) -> np.ndarray:
    """Alpha-blend a brownout layer whose opacity grows toward the frame edge nearest the
    ground. ``density`` in [0,1] scales overall opacity (0 = clean)."""
    if density <= 0:
        return img
    h, w = img.shape[:2]
    rng = np.random.default_rng(seed)
    gradient = np.linspace(1.0, 0.0, h) if from_bottom else np.linspace(0.0, 1.0, h)
    alpha = (gradient[:, None] * np.ones((1, w))) * density
    # textured dust
    texture = 0.5 + 0.5 * rng.random((h, w))
    alpha = np.clip(alpha * texture, 0.0, 1.0)
    if img.ndim == 3:
        c = img.shape[-1]
        col = np.broadcast_to(np.atleast_1d(color)[:c], (c,)).astype(float)
        col = col.reshape((1, 1, c))
        return img * (1 - alpha[..., None]) + col * alpha[..., None]
    col = float(np.mean(np.atleast_1d(color)))
    return img * (1 - alpha) + col * alpha
