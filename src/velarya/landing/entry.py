"""Entry + parachute trajectory generator — the atmospheric EDL phases down to powered-descent start.

Standalone 3-DoF planar entry dynamics (altitude h, downrange s, speed V, flight-path angle gamma)
through the Mars atmosphere, with a supersonic parachute deployed on a Mach trigger. Produces the
reference truth trajectory and phase markers that the full-EDL navigation sim and sensor scheduler
consume (entry blackout, parachute, RDA/vision activation altitudes, powered-descent handover).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from velarya.estimator.ins import MARS_G
from velarya.landing.atmosphere import atmosphere


@dataclass
class EntryConfig:
    mass_kg: float = 3000.0
    capsule_cda: float = 48.0        # Cd*A entry aeroshell (m^2)  -> ballistic coeff m/(Cd*A) ~62
    chute_cda: float = 180.0         # Cd*A supersonic disk-gap-band parachute (m^2)
    deploy_mach: float = 2.0         # deploy when Mach drops below this
    deploy_alt_max_m: float = 12000  # ...and below this altitude (whichever gates)
    powered_start_alt_m: float = 2000.0   # hand to powered descent here (RDA TRN per ExoMars)
    h0_m: float = 125000.0           # entry interface altitude
    v0_ms: float = 5500.0            # entry interface speed
    gamma0_deg: float = -15.0        # entry flight-path angle (negative = descending)
    g: float = MARS_G
    dt: float = 0.1


@dataclass
class EdlTrajectory:
    t: np.ndarray
    h: np.ndarray                    # altitude (m)
    v: np.ndarray                    # speed (m/s)
    gamma: np.ndarray                # flight-path angle (rad)
    s: np.ndarray                    # downrange (m)
    phase: list                      # per-sample phase label
    events: dict = field(default_factory=dict)   # phase -> (t, h, v)


def generate_edl_trajectory(cfg: EntryConfig | None = None) -> EdlTrajectory:
    """Integrate entry -> parachute down to powered-descent start; return the trajectory + events."""
    c = cfg or EntryConfig()
    h, v, g_fpa, s, t = c.h0_m, c.v0_ms, np.radians(c.gamma0_deg), 0.0, 0.0
    T, H, V, G, S, PH = [], [], [], [], [], []
    events = {"entry": (0.0, h, v)}
    phase = "entry"
    while h > c.powered_start_alt_m and t < 1200.0:
        rho = float(atmosphere(h)["density"])
        a_sound = float(atmosphere(h)["speed_of_sound"])
        cda = c.chute_cda if phase == "parachute" else c.capsule_cda
        drag = 0.5 * rho * v * v * cda / c.mass_kg          # deceleration (m/s^2)
        # planar point-mass dynamics (no lift, flat-planet, constant g — adequate for nav scenario)
        dv = -drag - c.g * np.sin(g_fpa)
        dgamma = (-c.g / max(v, 1.0)) * np.cos(g_fpa)       # gravity turn (drag has no lift term)
        v = max(v + dv * c.dt, 1.0)
        g_fpa = g_fpa + dgamma * c.dt
        h = h + v * np.sin(g_fpa) * c.dt
        s = s + v * np.cos(g_fpa) * c.dt
        t += c.dt
        # parachute deploy trigger
        if phase == "entry" and (v / a_sound) < c.deploy_mach and h < c.deploy_alt_max_m:
            phase = "parachute"
            events["parachute"] = (t, h, v)
        T.append(t)
        H.append(h)
        V.append(v)
        G.append(g_fpa)
        S.append(s)
        PH.append(phase)
    events["powered_start"] = (t, h, v)
    return EdlTrajectory(np.array(T), np.array(H), np.array(V), np.array(G), np.array(S), PH, events)
