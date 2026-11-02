"""Guidance: ZEM/ZEV lands on target with ~0 velocity; ellipse from cov; HDA-aware divert."""
from __future__ import annotations

import numpy as np

from velarya.estimator.ins import MARS_G
from velarya.landing.guidance import (
    choose_aimpoint,
    landing_ellipse,
    target_miss,
    zem_zev_accel,
)


def test_zem_zev_soft_lands_on_target():
    g = np.array([0.0, 0.0, -MARS_G])
    pos = np.array([120.0, -80.0, 1500.0])
    vel = np.array([15.0, 5.0, -45.0])
    target = np.array([0.0, 0.0, 0.0])
    dt, tgo = 0.05, 60.0
    while tgo > dt:
        a = zem_zev_accel(pos, vel, target, tgo, g)
        vel = vel + (a + g) * dt          # true dynamics: commanded accel + gravity
        pos = pos + vel * dt
        tgo -= dt
    assert np.linalg.norm(pos - target) < 2.0      # soft landing near the target
    assert np.linalg.norm(vel) < 2.0               # with near-zero velocity


def test_landing_ellipse_axes_and_orientation():
    cov = np.diag([9.0, 1.0])          # 3 m and 1 m sigma along E/N
    a, b, ang = landing_ellipse(cov, n_sigma=3.0)
    assert np.isclose(a, 9.0) and np.isclose(b, 3.0)   # 3*sigma
    assert abs(ang) < 1.0 or abs(abs(ang) - 180) < 1.0  # major axis along East


def test_target_miss():
    d, mag = target_miss(np.array([10.0, 20.0, 5.0]), np.array([13.0, 24.0, 0.0]))
    assert np.allclose(d, [3.0, 4.0]) and np.isclose(mag, 5.0)


def test_choose_aimpoint_diverts_when_target_unsafe():
    target = np.array([0.0, 0.0])
    pos = np.array([0.0, 0.0])
    safe = [np.array([30.0, 0.0]), np.array([200.0, 0.0])]   # one near, one far
    # target unsafe, generous reach -> divert to the nearest safe site
    ap = choose_aimpoint(target, safe, pos, tgo=40.0, a_lateral_max=2.0, target_is_safe=False)
    assert ap.diverted and ap.reachable and np.allclose(ap.xy, [30.0, 0.0])
    # target safe -> keep it
    ap2 = choose_aimpoint(target, safe, pos, tgo=40.0, a_lateral_max=2.0, target_is_safe=True)
    assert not ap2.diverted and np.allclose(ap2.xy, target)
    # target unsafe but nothing reachable -> flag unreachable
    ap3 = choose_aimpoint(target, [np.array([5000.0, 0.0])], pos, tgo=5.0, a_lateral_max=2.0, target_is_safe=False)
    assert not ap3.reachable
