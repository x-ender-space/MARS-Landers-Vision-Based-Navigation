"""Velocimetry: optical flow recovers a known image velocity; Doppler LS recovers a known 3-D velocity."""
from __future__ import annotations

import numpy as np

from velarya.landing.velocimetry import (
    descent_doppler_beams,
    doppler_velocity,
    optical_flow_velocity,
)


def test_optical_flow_recovers_known_velocity():
    rng = np.random.default_rng(0)
    img = rng.random((128, 128))                     # textured ground
    gsd, dt = 2.0, 0.1
    # vehicle moves +East 6 m/s, +North 4 m/s -> ground shifts opposite in the image
    v_true = np.array([6.0, 4.0])
    dx_px = int(round(-v_true[0] * dt / gsd))        # image east shift (opposite vehicle)
    dy_px = int(round(v_true[1] * dt / gsd))         # image down = South => +North -> -v handled in fn
    cur = np.roll(np.roll(img, dx_px, axis=1), -dy_px, axis=0)
    v_est, cov = optical_flow_velocity(img, cur, dt, gsd)
    assert np.allclose(v_est, v_true, atol=gsd / dt * 1.0)   # within ~1 px/frame
    assert cov.shape == (2, 2)


def test_doppler_recovers_3d_velocity():
    rng = np.random.default_rng(1)
    beams = descent_doppler_beams(tilt_deg=25.0)
    v_true = np.array([5.0, -3.0, -40.0])
    rates = beams @ v_true + rng.normal(0, 0.02, beams.shape[0])
    v_est, cov = doppler_velocity(rates, beams, sigma_ms=0.05)
    assert np.allclose(v_est, v_true, atol=0.3)
    assert cov.shape == (3, 3) and np.all(np.diag(cov) > 0)


def test_doppler_requires_three_beams():
    import pytest
    with pytest.raises(ValueError):
        doppler_velocity(np.array([1.0, 2.0]), np.eye(2))
