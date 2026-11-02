"""Fit the cheap, smooth Stage C/D parameters to real frames (companion spec §9).

The C/D fit (tau, airlight, noise) is dense and smooth and does NOT re-render Stage B, so it
runs fast on the laptop (and is exactly why C/D are post-processes). The expensive B/BRDF fit
(re-rendering per terrain unit) runs on Spark — same structure, different cost. Uses
scipy.optimize over the composite gap metric; bumps photometry_vNNN when it converges.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from velarya.synth.atmosphere.descent import AtmoParams, descent_atmosphere


@dataclass
class FitResult:
    tau_total: float
    airlight: float
    gap: float
    success: bool


def fit_atmosphere(
    real_frame: np.ndarray,
    surface_radiance: np.ndarray,
    altitude_m: float,
    *,
    tau0: float = 0.5,
    airlight0: float = 0.1,
) -> FitResult:
    """Fit (tau_total, airlight) so the hazed surface radiance matches the real frame.

    Calibration renders the *same* pose, so pixels correspond and pixel MSE is the correct,
    sensitive objective (the distribution-level gap metrics are for cross-scene acceptance,
    not same-scene fitting). Bounds keep parameters physical (tau >= 0, airlight in [0,1]).
    """

    def objective(p: np.ndarray) -> float:
        tau, air = float(p[0]), float(p[1])
        if tau < 0 or not (0.0 <= air <= 1.0):
            return 1e6
        atmo = AtmoParams(tau_total=tau, airlight=(air,))
        synth = descent_atmosphere(surface_radiance, altitude_m, atmo)
        return float(np.mean((real_frame - synth) ** 2))

    res = minimize(
        objective,
        x0=np.array([tau0, airlight0]),
        method="Nelder-Mead",
        options={"xatol": 1e-3, "fatol": 1e-5, "maxiter": 400},
    )
    return FitResult(
        tau_total=float(res.x[0]),
        airlight=float(res.x[1]),
        gap=float(res.fun),
        success=bool(res.success),
    )
