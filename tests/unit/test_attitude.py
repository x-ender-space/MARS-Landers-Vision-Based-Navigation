"""Attitude: TRIAD recovers a known rotation; sun/star updates make INS attitude (incl. yaw) observable."""
from __future__ import annotations

import numpy as np

from velarya.estimator.ins import MARS_G, ErrorStateINS, IMUNoise, quat_mult, quat_to_rot
from velarya.landing.attitude import StarTracker, SunSensor, rot_to_quat, triad


def _rand_quat(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def test_triad_recovers_known_attitude():
    rng = np.random.default_rng(0)
    q_true = _rand_quat(rng)
    R = quat_to_rot(q_true)                      # body->nav
    v1_nav = np.array([0.3, -0.5, 0.8])
    v1_nav /= np.linalg.norm(v1_nav)
    v2_nav = np.array([1.0, 0.2, 0.1])
    v2_nav /= np.linalg.norm(v2_nav)
    v1_body = R.T @ v1_nav
    v2_body = R.T @ v2_nav
    q_est = triad(v1_body, v2_body, v1_nav, v2_nav)
    R_est = quat_to_rot(q_est)
    assert np.allclose(R_est, R, atol=1e-6)


def test_rot_quat_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = _rand_quat(rng)
        R = quat_to_rot(q)
        q2 = rot_to_quat(R)
        assert np.allclose(quat_to_rot(q2), R, atol=1e-9)


def _yaw_error_deg(q_est, q_true):
    Rerr = quat_to_rot(q_est).T @ quat_to_rot(q_true)
    return abs(np.degrees(np.arctan2(Rerr[1, 0], Rerr[0, 0])))


def test_star_tracker_makes_yaw_observable():
    """With gyro drift, position-only aiding leaves yaw adrift; a star tracker pins it."""
    rng = np.random.default_rng(2)
    q_true = np.array([1.0, 0, 0, 0])
    w_true = np.array([0.0, 0.0, 0.01])  # yaw rate
    bg = np.array([0.0, 0.0, 2e-3])                                          # yaw gyro bias
    g = np.array([0, 0, -MARS_G])
    dt = 0.01

    def run(use_star):
        ins = ErrorStateINS(p=np.zeros(3), v=np.zeros(3), q=np.array([1.0, 0, 0, 0]),
                            P=np.diag([1]*3 + [0.5]*3 + [0.02]*3 + [1e-3]*3 + [1e-4]*3), noise=IMUNoise())
        qt = q_true.copy()
        st = StarTracker(sigma_rad=np.radians(0.02))
        for k in range(3000):
            ang = np.linalg.norm(w_true) * dt
            qt = quat_mult(qt, np.array([np.cos(ang/2), *(np.sin(ang/2)*w_true/np.linalg.norm(w_true))]))
            f = quat_to_rot(qt).T @ (-g)
            ins.predict(f + rng.normal(0, 0.02, 3), w_true + bg + rng.normal(0, 0.0015, 3), dt)
            if use_star and k % 100 == 0:
                ins.update_attitude(st.measure(qt, rng), sigma_rad=np.radians(0.02))
        return _yaw_error_deg(ins.q, qt)

    assert run(True) < 1.0                    # star tracker keeps yaw tight
    assert run(True) < 0.3 * run(False)       # far better than gyro-only


def _att_err_deg(qa, qb):
    d = abs(np.dot(qa / np.linalg.norm(qa), qb / np.linalg.norm(qb)))
    return float(np.degrees(2 * np.arccos(np.clip(d, -1, 1))))


def test_sun_update_reduces_attitude_error():
    rng = np.random.default_rng(3)
    sun_nav = np.array([0.4, 0.2, 0.9])
    sun_nav /= np.linalg.norm(sun_nav)
    q_true = np.array([np.cos(0.1), np.sin(0.1), 0, 0])   # 0.2 rad (11.5deg) roll truth
    ins = ErrorStateINS(p=np.zeros(3), v=np.zeros(3), q=np.array([1.0, 0, 0, 0]),
                        P=np.diag([1]*3 + [0.5]*3 + [0.1]*3 + [1e-3]*3 + [1e-4]*3), noise=IMUNoise())
    ss = SunSensor(sigma_rad=np.radians(0.1))
    before = _att_err_deg(ins.q, q_true)
    for _ in range(20):
        ins.update_sun(ss.measure(q_true, sun_nav, rng), sun_nav, sigma_rad=np.radians(0.1))
    after = _att_err_deg(ins.q, q_true)
    # a single sun vector observes only 2 of 3 DOF (rotation about the sun line is unobservable),
    # so it reduces but cannot zero a general attitude error -> full pointing needs a star tracker/TRIAD.
    assert before > 5.0 and after < 0.7 * before
