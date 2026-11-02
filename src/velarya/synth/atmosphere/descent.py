"""Stage C — altitude-dependent dust haze (companion spec §5).

Mars dust dominates contrast/color in real EDL frames, and the effect changes with altitude:
the dust column between camera and ground shrinks as the lander falls, so high frames are
hazy and low frames sharpen. Modeled as I_obs = I_surf*t + airlight*(1-t), with tau scaling
with the aerosol column BELOW the camera. A small skylight term (proportional to tau) fills
shadows so deep shadow is not pure black at high tau.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class AtmoParams:
    tau_total: float = 0.7  # scene-wide optical depth (clear ~0.4-0.9, dusty >2, storm >5)
    aerosol_scale_height_m: float = 11000.0
    airlight: tuple[float, ...] = field(default=(0.14, 0.09, 0.06))  # reddish-brown tint
    skylight_coeff: float = 0.05  # ambient ∝ tau, fills shadows


def descent_atmosphere(
    radiance: np.ndarray,
    altitude_m: float,
    atmo: AtmoParams | None = None,
    *,
    mu_view: float = 1.0,
    shadow_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply altitude-dependent haze to surface radiance.

    ``radiance`` is (H, W) for panchromatic or (H, W, C) for color; the airlight tuple is
    broadcast per channel for color, or its mean used for panchromatic.
    """
    atmo = atmo or AtmoParams()
    frac_below = 1.0 - np.exp(-altitude_m / atmo.aerosol_scale_height_m)
    tau_path = atmo.tau_total * frac_below / max(mu_view, 1e-3)
    t = np.exp(-tau_path)

    color = radiance.ndim == 3
    if color:
        c = radiance.shape[-1]
        air = np.asarray(atmo.airlight[:c], float)
        if air.size < c:
            air = np.full(c, float(np.mean(atmo.airlight)))
        air = air.reshape((1, 1, c))
    else:
        air = float(np.mean(atmo.airlight))

    out = radiance * t + air * (1.0 - t)

    # diffuse skylight fills shadows (proportional to tau)
    if shadow_mask is not None:
        sky = atmo.skylight_coeff * atmo.tau_total
        if color:
            out = out + (shadow_mask[..., None] * sky * air)
        else:
            out = out + (shadow_mask * sky * air)
    return out
