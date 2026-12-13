"""RDA — Ka-band Radar Doppler Altimeter (ExoMars/Schiaparelli heritage), standalone sensor model.

Provides altitude (nadir slant range to terrain) AND 3-D velocity (multi-beam Doppler) relative to the
surface. Turns on after front-shield release (~7 km) and is the primary terrain-relative velocity/altitude
source through parachute + powered descent; TRN begins at ~2 km. Reuses the Janus-beam Doppler model from
`landing.velocimetry`. Produces measurements for `ErrorStateINS.update_velocity` / `update_altimeter`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from velarya.landing.velocimetry import descent_doppler_beams, doppler_velocity


@dataclass
class RadarDopplerAltimeter:
    activation_alt_m: float = 7000.0          # on after front-shield release
    max_range_m: float = 7000.0               # beyond this, no terrain return
    alt_sigma_m: float = 1.0
    vel_sigma_ms: float = 0.05
    beam_tilt_deg: float = 25.0
    beams: np.ndarray = field(default=None)

    def __post_init__(self):
        if self.beams is None:
            self.beams = descent_doppler_beams(self.beam_tilt_deg)

    def available(self, altitude_m: float) -> bool:
        return altitude_m <= self.activation_alt_m and altitude_m <= self.max_range_m

    def measure(self, altitude_m: float, velocity_nav: np.ndarray, rng: np.random.Generator):
        """Return ``(altitude, cov_alt, velocity, cov_vel)`` or None if out of range.

        Altitude is the slant range projected to the vertical (nadir beam); velocity is the Janus-beam
        Doppler least-squares solve. Noise grows mildly with range (returned power falls off).
        """
        if not self.available(altitude_m):
            return None
        rfac = 1.0 + altitude_m / self.max_range_m                    # noise grows with range
        alt = altitude_m + rng.normal(0, self.alt_sigma_m * rfac)
        rates = self.beams @ np.asarray(velocity_nav, float) + rng.normal(0, self.vel_sigma_ms * rfac, len(self.beams))
        v, cov_v = doppler_velocity(rates, self.beams, sigma_ms=self.vel_sigma_ms * rfac)
        return float(alt), float((self.alt_sigma_m * rfac) ** 2), v, cov_v
