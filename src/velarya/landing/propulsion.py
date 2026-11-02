"""Propulsion: fuel + throttle model (standalone). Turns a commanded thrust-acceleration into the
*delivered* acceleration under thrust/throttle limits, and depletes propellant per the rocket equation.

Guidance produces a desired specific force (thrust accel); the engine can only deliver it within
[throttle_min, throttle_max]*thrust_max, and every newton-second costs propellant (mass flow = F/(Isp g0)).
This makes the descent realistic: throttle saturates on aggressive diverts, mass drops (so the same thrust
gives more accel later), and running out of fuel means no thrust. Usable on its own or in the GN&C loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Propulsion:
    dry_mass_kg: float
    fuel_mass_kg: float
    isp_s: float                       # specific impulse
    thrust_max_n: float                # max thrust at full throttle (all engines)
    throttle_min: float = 0.25         # deep-throttle floor when firing
    throttle_max: float = 1.0
    g0: float = 9.80665                # standard gravity for Isp accounting
    mass: float = field(init=False)
    fuel: float = field(init=False)

    def __post_init__(self) -> None:
        self.mass = self.dry_mass_kg + self.fuel_mass_kg
        self.fuel = self.fuel_mass_kg

    def apply(self, a_cmd_nav: np.ndarray, dt: float) -> tuple[np.ndarray, dict]:
        """Apply a commanded thrust-acceleration (m/s^2, nav frame) for ``dt``; return (a_delivered, info).

        ``info`` has throttle, mass, fuel, and flags ``saturated`` (hit thrust_max) / ``depleted``.
        """
        a_cmd = np.asarray(a_cmd_nav, float)
        mag = float(np.linalg.norm(a_cmd))
        if self.fuel <= 0.0 or mag < 1e-9:
            return np.zeros(3), dict(throttle=0.0, mass=self.mass, fuel=self.fuel,
                                     depleted=self.fuel <= 0.0, saturated=False)
        f_req = self.mass * mag                              # thrust magnitude to realise a_cmd
        thr = f_req / self.thrust_max_n
        saturated = thr > self.throttle_max
        thr = min(thr, self.throttle_max)
        if 0.0 < thr < self.throttle_min:
            thr = self.throttle_min                          # can't throttle below the floor while firing
        force = thr * self.thrust_max_n
        a_delivered = (force / self.mass) * (a_cmd / mag)    # along the commanded direction
        mdot = force / (self.isp_s * self.g0)
        dfuel = min(mdot * dt, self.fuel)
        self.fuel -= dfuel
        self.mass -= dfuel
        return a_delivered, dict(throttle=float(thr), mass=self.mass, fuel=self.fuel,
                                 depleted=self.fuel <= 0.0, saturated=saturated)

    @property
    def dv_remaining_ms(self) -> float:
        """Ideal delta-v still available (Tsiolkovsky) from current mass and dry mass."""
        return self.isp_s * self.g0 * float(np.log(self.mass / self.dry_mass_kg)) if self.mass > self.dry_mass_kg else 0.0

    @property
    def fuel_fraction(self) -> float:
        return self.fuel / self.fuel_mass_kg if self.fuel_mass_kg > 0 else 0.0
