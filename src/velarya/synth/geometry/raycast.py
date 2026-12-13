"""Cast-shadow ray-march against the DTM (companion spec §3/§4).

Shared by Stage A (acquisition sun, to mask un-recoverable albedo) and the round-trip /
Stage B verify (target sun). A pixel is shadowed if, marching toward the sun, any terrain
along the path rises above the straight line-of-sight to the sun. Pure numpy; numba is an
optional accelerator on Spark (the numpy path is correct and laptop-testable).
"""

from __future__ import annotations

import numpy as np


def cast_shadow_mask(
    dem: np.ndarray,
    gsd_m: float,
    sun_dir: np.ndarray,
    *,
    max_steps: int | None = None,
) -> np.ndarray:
    """Boolean (H, W) mask; True where the pixel is in cast shadow.

    ``sun_dir`` is a 3-vector (east, north, up) in world units. A near-zenith sun (small
    horizontal component) casts no shadows.
    """
    s = np.asarray(sun_dir, float)
    h, w = dem.shape
    horiz = np.hypot(s[0], s[1])
    if horiz < 1e-6:
        return np.zeros((h, w), dtype=bool)

    # step one pixel at a time along the sun azimuth; slope = up / horizontal distance
    az = np.array([s[0], s[1]]) / horiz  # unit horizontal direction toward sun
    tan_elev = s[2] / horiz  # rise in meters per meter of horizontal travel
    n_steps = max_steps if max_steps is not None else max(h, w)

    shadow = np.zeros((h, w), dtype=bool)
    yy, xx = np.mgrid[0:h, 0:w]
    base_z = dem
    for k in range(1, n_steps + 1):
        dx = az[0] * k
        dy = az[1] * k
        sx = np.round(xx + dx).astype(int)
        sy = np.round(yy + dy).astype(int)
        inb = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
        # height of the line-of-sight to the sun at this horizontal distance
        los_z = base_z + tan_elev * (k * gsd_m)
        terr_z = np.where(inb, dem[np.clip(sy, 0, h - 1), np.clip(sx, 0, w - 1)], -np.inf)
        shadow |= inb & (terr_z > los_z)
    return shadow
