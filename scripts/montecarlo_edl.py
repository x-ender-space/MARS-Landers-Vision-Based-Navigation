#!/usr/bin/env python
"""Monte-Carlo EDL dispersion campaign — the 'simulated N times' flight-credibility evidence.

Runs the full powered+terminal descent GN&C (ESKF INS + RDA velocity/altitude + vision TRN + MARCONI
horizontal + altimeter + sun/star, with FDIR, HDA retarget, ZEM/ZEV guidance and fuel/throttle-limited
propulsion) over N dispersed trials. Dispersions: handover state (entry/parachute nav error), atmosphere/
winds, IMU grade, sensor noise + dropouts, fuel/Isp, target hazard. Aggregates the LANDING ELLIPSE
(P50/P90/P99 miss to the aimpoint), success rate, fuel margin, and FDIR/divert statistics — the numbers a
mission requires. Uses the validated sensor-error models (vision accuracy from the real-descent validation
with an own-calibrated camera). Pure numpy (laptop)."""
from __future__ import annotations

import numpy as np

from velarya.estimator.ins import MARS_G, ErrorStateINS, IMUNoise, quat_to_rot
from velarya.landing.fdir import SensorHealth, imu_saturated, nis_gate
from velarya.landing.guidance import choose_aimpoint, target_miss, zem_zev_accel
from velarya.landing.propulsion import Propulsion

G = np.array([0.0, 0.0, -MARS_G])
BUDGET_M = 50.0          # precision-landing requirement: land within 50 m of the aimpoint


def trial(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    # --- dispersions (3-sigma realistic) ---
    nav_err0 = rng.normal(0, 60, 3); nav_err0[2] = rng.normal(0, 15)      # handover nav error (post-MARCONI)
    p_t = np.array([rng.normal(0, 120), rng.normal(0, 120), 2000 + rng.normal(0, 80)])
    v_t = np.array([rng.normal(0, 8), rng.normal(0, 8), -90 + rng.normal(0, 8)])
    q_t = np.array([1.0, 0, 0, 0]); w_body = rng.normal(0, 0.002, 3)
    ba = rng.normal(0, 0.04, 3); bg = rng.normal(0, 1.5e-3, 3)
    imu_degraded = rng.random() < 0.15
    accel_noise = 0.02 * (3 if imu_degraded else 1); gyro_noise = 0.0015 * (3 if imu_degraded else 1)
    fuel = 400.0 * rng.uniform(0.9, 1.1); isp = 220.0 * rng.uniform(0.98, 1.02)
    prop = Propulsion(1100.0, fuel, isp, 16000.0)
    wind = rng.normal(0, 0.05, 3)                                          # lateral disturbance accel
    vis_sigma = 2.0 * rng.uniform(0.7, 1.6)                                # own-calibrated camera TRN
    vis_lost = rng.random() < 0.05                                         # whole-trial vision outage
    marconi_ok = rng.random() > 0.10                                       # constellation availability
    target_safe = rng.random() > 0.30                                      # 30% target on a hazard -> divert
    safe_site = np.array([rng.uniform(25, 45) * np.cos(rng.uniform(0, 6.28)),
                          rng.uniform(25, 45) * np.sin(rng.uniform(0, 6.28))])  # nearest safe ground
    # --- estimator init ---
    ins = ErrorStateINS(p=p_t + nav_err0, v=v_t + rng.normal(0, 2, 3), q=q_t.copy(),
                        P=np.diag([80.0**2]*3 + [3.0**2]*3 + [0.03**2]*3 + [0.04**2]*3 + [1e-3**2]*3),
                        noise=IMUNoise(accel_noise, gyro_noise))
    health = SensorHealth()
    # --- HDA retarget at the decision altitude ---
    target = np.array([0.0, 0.0])
    ap = choose_aimpoint(target, [safe_site], ins.position[:2], tgo=40.0, a_lateral_max=4.0,
                         target_is_safe=target_safe)
    aim = ap.xy; diverted = ap.diverted
    # --- closed-loop descent ---
    dt = 0.05; sat_ct = 0; abort = False
    tgo0 = 2.0 * ins.position[2] / max(-ins.velocity[2], 5.0)   # natural soft-landing time (lin. decel)
    nstep = int((tgo0 + 30.0) / dt)
    for i in range(nstep):
        # ZEM/ZEV needs a planned-landing countdown, floored so the terminal gains stay bounded
        tgo = max(tgo0 - i * dt, 1.5)
        a_cmd = zem_zev_accel(ins.position, ins.velocity, np.array([aim[0], aim[1], 0.0]), tgo, G)
        if ins.position[2] < 30.0:   # terminal constant-velocity descent: track -1.5 m/s, null horizontal
            a_cmd[2] = MARS_G + 2.0 * (-1.2 - ins.velocity[2])   # hover thrust + velocity tracking
            a_cmd[:2] = -2.2 * ins.velocity[:2] - 0.8 * (ins.position[:2] - aim)
        a_cmd[2] = np.clip(a_cmd[2], -2, 9); a_cmd[:2] = np.clip(a_cmd[:2], -4, 4)  # propulsion authority
        a_del, info = prop.apply(a_cmd, dt); sat_ct += info["saturated"]
        if info["depleted"]:
            abort = True; break
        a_true = a_del + G + wind + rng.normal(0, 0.02, 3)
        v_t = v_t + a_true * dt; p_t = p_t + v_t * dt
        ang = np.linalg.norm(w_body) * dt + 1e-12
        q_t = _qmul(q_t, np.array([np.cos(ang/2), *(np.sin(ang/2)*w_body/ang)])); q_t /= np.linalg.norm(q_t)
        if p_t[2] <= 2.0:
            break
        # IMU + FDIR
        f_body = quat_to_rot(q_t).T @ a_del + ba + rng.normal(0, accel_noise, 3)
        gyro = w_body + bg + rng.normal(0, gyro_noise, 3)
        if not imu_saturated(f_body, gyro):
            ins.predict(f_body, gyro, dt)
        alt = p_t[2]
        # RDA velocity + altimeter (2% dropout each)
        if alt < 4000 and i % 4 == 0 and rng.random() > 0.02:
            ins.update_velocity(v_t + rng.normal(0, 0.1, 3), np.eye(3) * 0.1**2)
        if i % 2 == 0 and rng.random() > 0.02:
            ins.update_altimeter(p_t[2] + rng.normal(0, 1.0), 1.0)
        # MARCONI horizontal (if available)
        if marconi_ok and i % 20 == 0:
            z = np.array([p_t[0] + rng.normal(0, 80), p_t[1] + rng.normal(0, 80), ins.position[2]])
            ok, _ = nis_gate((z - ins.position)[:2], ins.P[:2, :2] + np.diag([80**2, 80**2]))
            health.report("marconi", ok)
            if ok: ins.update_position(z, np.diag([80**2, 80**2, 1e8]))
        # vision TRN (own-calibrated camera), 10% frame dropout
        if (not vis_lost) and 250 < alt < 4000 and i % 20 == 0 and rng.random() > 0.10:
            z = p_t + rng.normal(0, vis_sigma, 3)
            ok, _ = nis_gate((z - ins.position), ins.P[:3, :3] + np.diag([vis_sigma**2]*2 + [1e6]))
            health.report("vision", ok)
            if ok: ins.update_position(np.array([z[0], z[1], ins.position[2]]),
                                       np.diag([vis_sigma**2, vis_sigma**2, 1e6]))
    _, miss = target_miss(p_t, np.array([aim[0], aim[1], 0.0]))
    nav_err = float(np.linalg.norm(ins.position[:2] - p_t[:2]))
    v_touch = float(np.linalg.norm(v_t))                 # touchdown speed (soft-landing gate)
    landed = p_t[2] <= 5.0 and not abort
    success = landed and miss < BUDGET_M and v_touch < 3.0
    off = (p_t[:2] - np.array([aim[0], aim[1]]))         # touchdown offset vector to aimpoint (E,N)
    return dict(miss=float(miss), nav_err=nav_err, fuel_pct=100 * prop.fuel_fraction, success=success,
                landed=landed, abort=abort, diverted=diverted, vis_lost=vis_lost,
                imu_degraded=imu_degraded, v_touch=v_touch, dv_left=prop.dv_remaining_ms,
                off=(float(off[0]), float(off[1])))


def _qmul(a, b):
    aw, ax, ay, az = a; bw, bx, by, bz = b
    return np.array([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw])


def main(N=1000):
    R = [trial(s) for s in range(N)]
    miss = np.array([r["miss"] for r in R]); nav = np.array([r["nav_err"] for r in R])
    fuel = np.array([r["fuel_pct"] for r in R]); succ = np.array([r["success"] for r in R])
    print(f"=== MONTE-CARLO EDL DISPERSION CAMPAIGN | N={N} trials ===")
    print(f"success rate (landed within {BUDGET_M:.0f} m, fuel>0): {100*succ.mean():.1f}%")
    print(f"landed rate: {100*np.mean([r['landed'] for r in R]):.1f}%  | fuel-depletion aborts: "
          f"{100*np.mean([r['abort'] for r in R]):.1f}%  | HDA diverts: {100*np.mean([r['diverted'] for r in R]):.0f}%")
    print(f"--- landing ellipse, ALL trials (miss to aimpoint, m) ---")
    print(f"  P50 {np.percentile(miss,50):6.1f}   P90 {np.percentile(miss,90):6.1f}   "
          f"P99 {np.percentile(miss,99):6.1f}   max {miss.max():6.1f}")
    nom = np.array([r["miss"] for r in R if not r["vis_lost"]])    # nominal (vision TRN available)
    print(f"--- landing ellipse, vision-available ({len(nom)}) ---")
    print(f"  P50 {np.percentile(nom,50):6.1f}   P90 {np.percentile(nom,90):6.1f}   "
          f"P99 {np.percentile(nom,99):6.1f}   max {nom.max():6.1f}")
    vt = np.array([r["v_touch"] for r in R])
    print(f"--- touchdown speed (m/s, soft<3) --- P50 {np.percentile(vt,50):.2f}  P99 {np.percentile(vt,99):.2f}")
    print(f"--- nav error at touchdown (m) --- P50 {np.percentile(nav,50):.1f}  P99 {np.percentile(nav,99):.1f}")
    print(f"--- fuel remaining (%) --- P50 {np.percentile(fuel,50):.0f}  P1(worst) {np.percentile(fuel,1):.0f}  "
          f"min {fuel.min():.0f}")
    # robustness slices
    fail = [r for r in R if not r["success"]]
    if fail:
        bad_miss = sum(1 for r in fail if r["miss"] >= BUDGET_M); bad_v = sum(1 for r in fail if r["v_touch"] >= 3.0)
        print(f"--- failures ({len(fail)}): {bad_miss} miss>budget, {bad_v} hard-touchdown, "
              f"{sum(r['abort'] for r in fail)} fuel-abort, {sum(1 for r in fail if not r['landed'])} no-land")
    vl = [r for r in R if r["vis_lost"]]; idg = [r for r in R if r["imu_degraded"]]
    if vl: print(f"--- robustness: vision-outage trials ({len(vl)}): success "
                 f"{100*np.mean([r['success'] for r in vl]):.0f}%, P90 miss {np.percentile([r['miss'] for r in vl],90):.1f} m")
    if idg: print(f"--- robustness: degraded-IMU trials ({len(idg)}): success "
                  f"{100*np.mean([r['success'] for r in idg]):.0f}%")
    print("(landing ellipse + success rate = the statistical 'it works' evidence for a lander.)")


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
