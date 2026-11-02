"""Error-state aided INS: propagation correctness, vision-aided drift bound, bias observability."""
from __future__ import annotations

import numpy as np

from velarya.estimator.ins import MARS_G, ErrorStateINS, IMUNoise, quat_to_rot


def _identity_ins(p0, v0):
    return ErrorStateINS(
        p=np.array(p0, float), v=np.array(v0, float), q=np.array([1.0, 0, 0, 0]),
        P=np.diag([5.0**2] * 3 + [1.0**2] * 3 + [0.05**2] * 3 + [0.02**2] * 3 + [0.001**2] * 3),
        noise=IMUNoise(),
    )


def test_noise_free_propagation_matches_analytic():
    # constant nav-frame acceleration, identity attitude -> exact kinematics
    a_nav = np.array([0.5, -0.3, 1.2])
    g = np.array([0, 0, -MARS_G])
    ins = _identity_ins([0, 0, 3000.0], [10.0, 5.0, -40.0])
    ins.noise = IMUNoise(0, 0, 0, 0)
    f_body = a_nav - g  # accel meas = specific force (attitude = I)
    dt, N = 0.01, 500
    for _ in range(N):
        ins.predict(f_body, np.zeros(3), dt)
    t = dt * N
    p_true = np.array([0, 0, 3000.0]) + np.array([10.0, 5.0, -40.0]) * t + 0.5 * a_nav * t * t
    assert np.allclose(ins.position, p_true, atol=1e-3)


def test_vision_aided_beats_dead_reckoning_and_observes_bias():
    rng = np.random.default_rng(0)
    true_ba = np.array([0.05, -0.04, 0.06])   # unknown accelerometer bias
    a_nav = np.array([0.2, 0.1, 1.5])
    g = np.array([0, 0, -MARS_G])
    dt, N = 0.01, 4000                         # 40 s
    p0, v0 = np.array([0, 0, 3000.0]), np.array([12.0, 6.0, -35.0])

    def run(aided):
        ins = _identity_ins(p0, v0)
        p_t, v_t = p0.copy(), v0.copy()
        errs = []
        for k in range(N):
            # truth
            p_t = p_t + v_t * dt + 0.5 * a_nav * dt * dt
            v_t = v_t + a_nav * dt
            # IMU sample (biased + noisy)
            f = (a_nav - g) + true_ba + rng.normal(0, 0.02, 3)
            ins.predict(f, rng.normal(0, 0.0015, 3), dt)
            if aided and k % 100 == 0:           # 1 Hz vision position fix
                ins.update_position(p_t + rng.normal(0, 1.0, 3), np.eye(3) * 1.0**2)
            errs.append(np.linalg.norm(ins.position - p_t))
        return np.array(errs), ins

    err_dr, _ = run(False)
    err_aided, ins = run(True)
    assert err_aided[-1] < 5.0                    # aided stays metric-accurate
    assert err_aided[-1] < 0.1 * err_dr[-1]       # >10x better than dead reckoning
    assert np.linalg.norm(ins.b_a - true_ba) < np.linalg.norm(true_ba)  # bias partly observed


def test_velocity_update_reduces_velocity_error():
    rng = np.random.default_rng(1)
    ins = _identity_ins([0, 0, 2000.0], [30.0, 0.0, -50.0])
    g = np.array([0, 0, -MARS_G])
    for k in range(200):
        ins.predict((np.array([0, 0, 0.0]) - g) + rng.normal(0, 0.05, 3), np.zeros(3), 0.01)
    before = abs(ins.velocity[0] - 30.0)
    ins.update_velocity(np.array([30.0, 0.0, -50.0]), np.eye(3) * 0.2**2)  # Doppler/flow
    after = abs(ins.velocity[0] - 30.0)
    assert after < before
