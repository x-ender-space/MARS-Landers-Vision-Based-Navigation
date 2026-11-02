#!/usr/bin/env python
"""IMU-aided descent: what merging inertial with vision buys, and how it carries the terminal phase.

Simulates a Mars powered descent (3 km -> touchdown) with a 100 Hz IMU (accel+gyro, biased+noisy), a
1 Hz vision position fix (sigma ~1 m at altitude, matching the render-and-compare accuracy sweep), a 10 Hz
altimeter, and a 5 Hz Doppler/optical-flow velocity. Compares three estimators on the SAME truth+IMU:
  A  IMU-only (dead reckoning)                      -> drifts
  B  IMU + vision + altimeter + Doppler (full)      -> metric, bounded
  C  IMU + vision that DROPS OUT below 600 m + altimeter + Doppler  -> inertial+Doppler carry terminal
Reports horizontal error at altitude milestones and at touchdown. Pure numpy (laptop)."""
from __future__ import annotations

import numpy as np

from velarya.estimator.ins import MARS_G, ErrorStateINS, IMUNoise, quat_to_rot

RATE = 100.0
DT = 1.0 / RATE
G = np.array([0.0, 0.0, -MARS_G])
SIG_VIS, SIG_ALT, SIG_DOP = 1.0, 1.0, 0.1


def truth_trajectory():
    """A decelerating powered descent with a horizontal divert; returns per-step truth + IMU."""
    p = np.array([0.0, 0.0, 3000.0])
    v = np.array([22.0, 12.0, -45.0])
    q = np.array([1.0, 0.0, 0.0, 0.0])
    w_body = np.array([0.002, -0.0015, 0.003])  # slow reorientation
    steps = []
    t = 0.0
    while p[2] > 50.0 and t < 200.0:
        # guidance-like accel: null horizontal velocity, mild constant vertical deceleration
        a_nav = np.array([-0.2 * v[0], -0.2 * v[1], 0.30])
        f_body = quat_to_rot(q).T @ (a_nav - G)      # specific force truth (nav->body)
        steps.append((p.copy(), v.copy(), q.copy(), f_body.copy(), w_body.copy()))
        # integrate truth
        p = p + v * DT + 0.5 * a_nav * DT * DT
        v = v + a_nav * DT
        ang = np.linalg.norm(w_body) * DT
        dq = np.array([np.cos(ang / 2), *(np.sin(ang / 2) * w_body / (np.linalg.norm(w_body) + 1e-12))])
        q = _qmul(q, dq); q = q / np.linalg.norm(q)
        t += DT
    return steps


def _qmul(a, b):
    aw, ax, ay, az = a; bw, bx, by, bz = b
    return np.array([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw])


def make_ins(p0, v0, q0):
    return ErrorStateINS(
        p=p0.copy(), v=v0.copy(), q=q0.copy(),
        P=np.diag([30.0**2]*3 + [2.0**2]*3 + [0.03**2]*3 + [0.03**2]*3 + [5e-4**2]*3),
        noise=IMUNoise(),
    )


def run(mode, steps, seed=0):
    rng = np.random.default_rng(seed)
    ba = np.array([0.05, -0.04, 0.06]); bg = np.array([2e-3, -1e-3, 1.5e-3])  # true IMU biases
    p0, v0, q0, _, _ = steps[0]
    ins = make_ins(p0 + rng.normal(0, 20, 3), v0 + rng.normal(0, 1.5, 3), q0)
    milestones = {}; targets = [3000, 2000, 1000, 600, 200]
    for k, (p_t, v_t, q_t, f_t, w_t) in enumerate(steps):
        accel = f_t + ba + rng.normal(0, 0.02, 3)
        gyro = w_t + bg + rng.normal(0, 0.0015, 3)
        ins.predict(accel, gyro, DT)
        if mode != "A":
            if k % 20 == 0:                                   # 5 Hz Doppler/flow velocity
                ins.update_velocity(v_t + rng.normal(0, SIG_DOP, 3), np.eye(3) * SIG_DOP**2)
            if k % 10 == 0:                                   # 10 Hz altimeter
                ins.update_altimeter(p_t[2] + rng.normal(0, SIG_ALT), SIG_ALT)
            vision_on = not (mode == "C" and p_t[2] < 600.0)  # C: vision drops below 600 m
            if k % 100 == 0 and vision_on:                    # 1 Hz vision position fix
                ins.update_position(p_t + rng.normal(0, SIG_VIS, 3), np.eye(3) * SIG_VIS**2)
        herr = float(np.linalg.norm(ins.position[:2] - p_t[:2]))
        for tgt in targets:
            if tgt not in milestones and p_t[2] <= tgt:
                milestones[tgt] = herr
    milestones["touchdown"] = float(np.linalg.norm(ins.position[:2] - steps[-1][0][:2]))
    return milestones


def main():
    steps = truth_trajectory()
    print(f"descent: {len(steps)} IMU samples ({len(steps)*DT:.0f} s), 3000 m -> {steps[-1][0][2]:.0f} m")
    labels = {"A": "IMU-only (dead reckon)", "B": "IMU+vision+alt+Doppler",
              "C": "IMU+vision(drop<600m)+alt+Doppler"}
    cols = [3000, 2000, 1000, 600, 200, "touchdown"]
    hdr = f"{'config':<34}" + "".join(f"{str(c):>10}" for c in cols)
    print(hdr)
    for mode in ["A", "B", "C"]:
        # average over seeds for stability
        ms = [run(mode, steps, seed=s) for s in range(8)]
        row = f"{labels[mode]:<34}"
        for c in cols:
            vals = [m[c] for m in ms if c in m]
            row += f"{np.mean(vals):>9.1f}m" if vals else f"{'-':>10}"
        print(row)
    print("(horizontal error, m. B vs A = the inertial+vision fusion win; C vs B = IMU/Doppler carrying")
    print(" the terminal phase where absolute map-matching degrades <600 m.)")


if __name__ == "__main__":
    main()
