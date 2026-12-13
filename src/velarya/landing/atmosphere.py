"""Mars atmosphere model (NASA Glenn analytic) — density/pressure/temperature/speed-of-sound vs altitude.

Standalone. Feeds the entry/parachute aerodynamics and the Mach-based parachute-deploy trigger. The
two-zone T/p fit is the NASA Glenn Mars Atmosphere Model; density follows the ideal-gas law for the
CO2-dominated atmosphere.
"""
from __future__ import annotations

import numpy as np

R_SPECIFIC = 191.8   # J/(kg·K), CO2-dominated Mars atmosphere
GAMMA = 1.29         # ratio of specific heats for CO2


def atmosphere(altitude_m) -> dict:
    """Return density (kg/m^3), pressure (kPa), temperature (K) and speed of sound (m/s) at altitude.

    Valid for altitudes above the areoid up to the upper model; clamps negative altitudes to 0.
    Accepts scalars or arrays.
    """
    h = np.clip(np.asarray(altitude_m, float), 0.0, None)
    T_C = np.where(h < 7000.0, -31.0 - 0.000998 * h, -23.4 - 0.00222 * h)   # Celsius (two zones)
    p_kpa = 0.699 * np.exp(-0.00009 * h)                                     # kPa
    # floor the temperature: the linear fit is only valid to ~90 km; the upper atmosphere is
    # roughly isothermal (~110 K), which also keeps density and speed-of-sound physical at entry.
    T_K = np.maximum(T_C + 273.1, 110.0)
    rho = p_kpa / (0.1921 * T_K)                                            # kg/m^3
    a = np.sqrt(GAMMA * R_SPECIFIC * T_K)                                    # speed of sound
    return dict(density=rho, pressure_kpa=p_kpa, temperature_k=T_K, speed_of_sound=a)


def mach(velocity_ms, altitude_m) -> float:
    """Mach number for a speed at altitude (for the parachute-deploy trigger)."""
    return float(np.asarray(velocity_ms, float) / atmosphere(altitude_m)["speed_of_sound"])
