"""Propulsion: thrust cap limits delivered accel, fuel depletes per Isp, dry-out -> no thrust, dv sane."""
from __future__ import annotations

import numpy as np

from velarya.landing.propulsion import Propulsion


def _engine():
    return Propulsion(dry_mass_kg=800.0, fuel_mass_kg=400.0, isp_s=220.0,
                      thrust_max_n=12000.0, throttle_min=0.25, throttle_max=1.0)


def test_thrust_saturates_and_caps_accel():
    e = _engine()
    a_max = e.thrust_max_n / e.mass                         # full-throttle accel at current mass
    a_del, info = e.apply(np.array([0.0, 0.0, 100.0]), 0.1)  # command far above capability
    assert info["saturated"]
    assert np.isclose(np.linalg.norm(a_del), a_max, rtol=1e-6)
    assert np.allclose(a_del / np.linalg.norm(a_del), [0, 0, 1])  # keeps commanded direction


def test_fuel_depletes_per_isp():
    e = _engine()
    f0 = e.fuel
    force = 0.5 * e.thrust_max_n
    a_cmd = force / e.mass
    _, info = e.apply(np.array([0.0, 0.0, a_cmd]), 1.0)     # ~half throttle for 1 s
    expected_mdot = force / (e.isp_s * e.g0)
    assert np.isclose(f0 - info["fuel"], expected_mdot, rtol=0.05)
    assert info["mass"] < e.dry_mass_kg + f0


def test_runs_out_of_fuel():
    e = Propulsion(dry_mass_kg=100.0, fuel_mass_kg=1.0, isp_s=200.0, thrust_max_n=5000.0)
    for _ in range(200):
        e.apply(np.array([0.0, 0.0, 40.0]), 0.5)
    assert e.fuel == 0.0
    a_del, info = e.apply(np.array([0.0, 0.0, 40.0]), 0.5)
    assert info["depleted"] and np.allclose(a_del, 0.0)     # no thrust once dry


def test_delta_v_is_tsiolkovsky():
    e = _engine()
    dv = e.dv_remaining_ms
    assert np.isclose(dv, e.isp_s * e.g0 * np.log((e.dry_mass_kg + e.fuel_mass_kg) / e.dry_mass_kg))
    assert dv > 0
