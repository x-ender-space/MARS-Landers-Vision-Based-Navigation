#!/usr/bin/env python
"""Capstone: closed-loop PRECISION LANDING to a specific target, composing every landing component.

  HDA (landing.hazard)      -> hazard map from the DTM; the target sits on a boulder field -> retarget.
  Nav (estimator.ins)       -> IMU strapdown + vision + Doppler velocity + sun/star attitude updates.
  Attitude (landing.attitude), Velocimetry (landing.velocimetry), Guidance (landing.guidance) each
  plug in as independent modules; the guidance flies the NAV ESTIMATE (not truth) to the aimpoint.

Reports: was the target unsafe, did we divert, control miss to the aimpoint, nav error, attitude error,
and the 3-sigma landing ellipse. Pure numpy (laptop). Each module is also usable on its own."""
from __future__ import annotations

import numpy as np

from velarya.estimator.ins import MARS_G, ErrorStateINS, IMUNoise, quat_to_rot
from velarya.landing.attitude import StarTracker, SunSensor
from velarya.landing.guidance import choose_aimpoint, landing_ellipse, target_miss, zem_zev_accel
from velarya.landing.hazard import hazard_map, safe_sites, select_landing_site
from velarya.landing.velocimetry import descent_doppler_beams, doppler_velocity

G = np.array([0.0, 0.0, -MARS_G])


def build_scene(n=400, gsd=1.0):
    """Flat plain with a boulder field ON the target (forces a divert) and safe ground around it."""
    rng = np.random.default_rng(0)
    dtm = 0.02 * rng.standard_normal((n, n))            # mild background roughness
    c = n // 2
    for _ in range(220):                                # boulder field centered on the target
        r, cc = rng.integers(c - 25, c + 25, 2)
        dtm[r - 1:r + 2, cc - 1:cc + 2] += rng.uniform(0.5, 1.2)
    return dtm, gsd, (c, c)


def cell_to_xy(rc, n, gsd):
    r, c = rc
    return np.array([(c - n // 2) * gsd, (n // 2 - r) * gsd])   # East, North (nav frame, target at origin)


def run(seed=0):
    n, gsd = 400, 1.0
    dtm, gsd, trc = build_scene(n, gsd)
    # --- HDA: hazard map -> is the target safe? -> aimpoint ---
    score, unsafe = hazard_map(dtm, gsd, max_slope_deg=12.0, max_roughness_m=0.25)
    target_safe = not unsafe[trc]
    site = select_landing_site(trc, unsafe, gsd, lander_radius_m=4.0)   # nearest safe cell (minimal divert)
    sites_xy = [cell_to_xy((site.row, site.col), n, gsd)] if site else []
    target_xy = cell_to_xy(trc, n, gsd)                  # (0,0)

    # --- closed-loop descent ---
    rng = np.random.default_rng(seed)
    T, dt = 70.0, 0.01                                   # 70 s descent, 100 Hz IMU
    p_t = np.array([80.0, -60.0, 2000.0])                # true start (offset from target)
    v_t = np.array([5.0, 4.0, -30.0])
    q_t = np.array([1.0, 0.0, 0.0, 0.0]); w_body = np.array([0.001, -0.0008, 0.0015])
    ba, bg = np.array([0.05, -0.04, 0.06]), np.array([2e-3, -1e-3, 1.5e-3])
    sun_nav = np.array([0.4, 0.2, 0.88]); sun_nav /= np.linalg.norm(sun_nav)
    beams = descent_doppler_beams(25.0)
    ss, st = SunSensor(np.radians(0.1)), StarTracker(np.radians(0.02))
    ins = ErrorStateINS(p=p_t + rng.normal(0, 20, 3), v=v_t + rng.normal(0, 1.5, 3), q=q_t.copy(),
                        P=np.diag([30.0**2]*3 + [2.0**2]*3 + [0.05**2]*3 + [0.03**2]*3 + [5e-4**2]*3),
                        noise=IMUNoise())
    aim_xy, diverted, decided = target_xy, False, False
    steps = int(T / dt)
    for k in range(steps):
        tgo = max(T - k * dt, 0.1)
        # decision altitude ~1000 m: pick the aimpoint (target if safe, else nearest safe reachable)
        if not decided and ins.position[2] < 1000.0:
            ap = choose_aimpoint(target_xy, sites_xy, ins.position[:2], tgo, a_lateral_max=3.0,
                                 target_is_safe=target_safe)
            aim_xy, diverted = ap.xy, ap.diverted; decided = True
        # guidance on the NAV ESTIMATE
        a_cmd = zem_zev_accel(ins.position, ins.velocity, np.array([*aim_xy, 0.0]), tgo, G)
        a_cmd[2] = np.clip(a_cmd[2], -1.0, 8.0); a_cmd[:2] = np.clip(a_cmd[:2], -4.0, 4.0)  # thrust limits
        # truth integration (commanded thrust + gravity + small disturbance)
        a_true = a_cmd + G + rng.normal(0, 0.02, 3)
        v_t = v_t + a_true * dt; p_t = p_t + v_t * dt
        ang = np.linalg.norm(w_body) * dt
        q_t = _qmul(q_t, np.array([np.cos(ang/2), *(np.sin(ang/2)*w_body/np.linalg.norm(w_body))])); q_t /= np.linalg.norm(q_t)
        if p_t[2] <= 2.0:
            break
        # IMU (specific force = thrust accel, body frame) + propagate
        f_body = quat_to_rot(q_t).T @ a_cmd + ba + rng.normal(0, 0.02, 3)
        ins.predict(f_body, w_body + bg + rng.normal(0, 0.0015, 3), dt)
        # sensor updates
        if k % 20 == 0:                                  # 5 Hz Doppler velocity
            rates = beams @ v_t + rng.normal(0, 0.02, 4)
            v_meas, vcov = doppler_velocity(rates, beams); ins.update_velocity(v_meas, vcov)
        if k % 10 == 0:                                  # 10 Hz altimeter
            ins.update_altimeter(p_t[2] + rng.normal(0, 1.0), 1.0)
        if k % 50 == 0:                                  # 2 Hz sun sensor
            ins.update_sun(ss.measure(q_t, sun_nav, rng), sun_nav, np.radians(0.1))
        if k % 100 == 0:                                 # 1 Hz star tracker
            ins.update_attitude(st.measure(q_t, rng), np.radians(0.02))
        if k % 100 == 0 and p_t[2] > 600.0:              # 1 Hz vision position (drops <600 m)
            ins.update_position(p_t + rng.normal(0, 1.0, 3), np.eye(3) * 1.0**2)
    att_err = float(np.degrees(2 * np.arccos(np.clip(abs(np.dot(ins.q/np.linalg.norm(ins.q), q_t/np.linalg.norm(q_t))), -1, 1))))
    return dict(
        target_safe=target_safe, diverted=diverted,
        aim_xy=aim_xy, touchdown_xy=p_t[:2],
        control_miss=float(np.linalg.norm(p_t[:2] - aim_xy)),
        nav_err=float(np.linalg.norm(ins.position[:2] - p_t[:2])),
        att_err_deg=att_err, ellipse=landing_ellipse(ins.P[0:2, 0:2], 3.0),
        touchdown_alt=float(p_t[2]),
    )


def _qmul(a, b):
    aw, ax, ay, az = a; bw, bx, by, bz = b
    return np.array([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw])


def main():
    R = [run(s) for s in range(8)]
    r0 = R[0]
    print("=== PRECISION LANDING (HDA + INS + attitude + velocimetry + guidance) ===")
    print(f"target on hazard: {not r0['target_safe']}  |  diverted to safe site: {r0['diverted']}"
          f"  |  aimpoint {r0['aim_xy'].round(1)} m from target")
    cm = np.mean([r['control_miss'] for r in R]); nav = np.mean([r['nav_err'] for r in R])
    att = np.mean([r['att_err_deg'] for r in R]); alt = np.mean([r['touchdown_alt'] for r in R])
    a, b, ang = r0['ellipse']
    print(f"touchdown alt: {alt:.1f} m")
    print(f"control miss to aimpoint: {cm:.2f} m (mean of 8)")
    print(f"nav position error:       {nav:.2f} m")
    print(f"attitude error:           {att:.2f} deg")
    print(f"3-sigma landing ellipse:  {a:.1f} x {b:.1f} m @ {ang:.0f} deg")
    print("(target sat on a boulder field -> HDA diverted to safe ground; guidance flew the nav estimate")
    print(" there; IMU+Doppler carried the sub-600 m phase; sun+star kept attitude for pointing.)")


if __name__ == "__main__":
    main()
