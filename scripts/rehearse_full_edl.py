#!/usr/bin/env python
"""FULL EDL navigation: entry -> parachute -> powered -> terminal -> touchdown, one continuous chain.

Composes every Phase-1 module: entry/atmosphere trajectory, phase-scheduled sensor suite (IMU always;
MARCONI after blackout; RDA + vision in descent; sun/star attitude), FDIR (IMU-saturation + NIS gating +
isolation), and the aided INS. Shows the core EDL nav story: the IMU drifts through entry *blackout*,
MARCONI snaps the horizontal back after blackout, RDA + vision refine through descent, and guidance lands
it. Reports horizontal nav error at each phase transition. Pure numpy (laptop)."""
from __future__ import annotations

import numpy as np

from velarya.estimator.ins import MARS_G, ErrorStateINS, IMUNoise, quat_to_rot
from velarya.landing.atmosphere import atmosphere
from velarya.landing.entry import EntryConfig, generate_edl_trajectory
from velarya.landing.fdir import SensorHealth, imu_saturated, nis_gate
from velarya.landing.guidance import zem_zev_accel
from velarya.landing.phases import EdlPhase, SensorSchedule, phase_for
from velarya.landing.propulsion import Propulsion
from velarya.landing.radio_nav import default_constellation
from velarya.landing.rda import RadarDopplerAltimeter

G = np.array([0.0, 0.0, -MARS_G])


def run(seed=0):
    rng = np.random.default_rng(seed)
    cfg = EntryConfig()
    tr = generate_edl_trajectory(cfg)
    sch = SensorSchedule()
    con = default_constellation()
    rda = RadarDopplerAltimeter()
    health = SensorHealth()
    ba, bg = np.array([0.03, -0.02, 0.04]), np.array([1e-3, -8e-4, 1.2e-3])

    # truth + estimate init at entry interface (large initial uncertainty)
    p_t = np.array([0.0, 0.0, tr.h[0]])
    g0 = tr.gamma[0]
    v_t = tr.v[0] * np.array([np.cos(g0), 0.0, np.sin(g0)])
    # entry-interface state known from cruise nav to ~hundreds of m / few m/s
    ins = ErrorStateINS(p=p_t + rng.normal(0, 300, 3), v=v_t + rng.normal(0, 5, 3), q=np.array([1.0, 0, 0, 0]),
                        P=np.diag([300.0**2]*3 + [5.0**2]*3 + [0.1**2]*3 + [0.05**2]*3 + [1e-3**2]*3),
                        noise=IMUNoise())
    milestones = {}
    marked = set()

    def herr():
        return float(np.linalg.norm(ins.position[:2] - p_t[:2]))

    # ---- atmospheric phases (entry + parachute), from entry.py truth ----
    dt = cfg.dt
    for k in range(1, len(tr.t)):
        h = tr.h[k]; v = tr.v[k]; gam = tr.gamma[k]
        chute = tr.phase[k] == "parachute"
        phase = phase_for(h, chute_deployed=chute, powered_started=False)
        # truth 3D state
        p_t = np.array([tr.s[k], 0.0, h])
        v_t = v * np.array([np.cos(gam), 0.0, np.sin(gam)])
        # specific force = aerodynamic drag deceleration (what the accelerometer senses), nav frame
        rho = float(atmosphere(h)["density"]); cda = cfg.chute_cda if chute else cfg.capsule_cda
        a_drag = 0.5 * rho * v * v * cda / cfg.mass_kg
        vhat = np.array([np.cos(gam), 0.0, np.sin(gam)])
        f_nav = -a_drag * vhat
        f_body = f_nav + ba + rng.normal(0, 0.02, 3)          # identity attitude for entry capsule
        gyro = bg + rng.normal(0, 0.0015, 3)
        if not imu_saturated(f_body, gyro):                    # FDIR: don't integrate saturated IMU
            ins.predict(f_body, gyro, dt)
        act = sch.active(h, phase)
        # MARCONI after blackout: position fix (horizontal)
        if act["marconi"] and k % 10 == 0:
            idx, pr = con.measure(p_t, rng, in_blackout=act["blackout"])
            fix = con.position_fix(idx, pr, guess=ins.position) if len(idx) >= 4 else None
            if fix is not None:
                pos, cov = fix
                ok, _ = nis_gate((pos - ins.position)[:2], (ins.P[:2, :2] + cov[:2, :2]))
                health.report("marconi", ok)
                if ok and health.healthy("marconi"):
                    ins.update_position(np.array([pos[0], pos[1], ins.position[2]]),
                                        np.diag([cov[0, 0], cov[1, 1], 1e8]))
        # RDA (altitude + velocity) once in range
        if act["rda"] and k % 5 == 0:
            out = rda.measure(h, v_t, rng)
            if out:
                alt, cva, vel, cvv = out
                ins.update_altimeter(alt, np.sqrt(cva)); ins.update_velocity(vel, cvv)
        # record milestones
        for name, cond in [("entry_start", k == 1), ("blackout_exit", h < sch.blackout_alt_lo_m),
                           ("parachute", chute), ("rda_on", h < sch.rda_alt_max_m),
                           ("vision_band", h < sch.vision_alt_hi_m)]:
            if cond and name not in marked:
                milestones[name] = (h, herr()); marked.add(name)

    # ---- powered + terminal descent (guidance + propulsion + all sensors) ----
    prop = Propulsion(1100.0, 400.0, 220.0, 16000.0)
    dt = 0.02; T = 60.0; p_t2 = p_t.copy(); v_t2 = v_t.copy()
    target = np.array([p_t2[0], p_t2[1], 0.0])            # land locally (null horizontal + descend)
    for i in range(int(T / dt)):
        tgo = max(T - i * dt, 0.1)
        a_cmd = zem_zev_accel(ins.position, ins.velocity, target, tgo, G)
        a_cmd[2] = np.clip(a_cmd[2], -1, 8); a_cmd[:2] = np.clip(a_cmd[:2], -5, 5)
        a_del, info = prop.apply(a_cmd, dt)
        v_t2 = v_t2 + (a_del + G) * dt; p_t2 = p_t2 + v_t2 * dt
        if p_t2[2] <= 2.0:
            break
        f_body = a_del + ba + rng.normal(0, 0.02, 3); ins.predict(f_body, bg + rng.normal(0, 0.0015, 3), dt)
        phase = phase_for(p_t2[2], True, True)
        act = sch.active(p_t2[2], phase)
        if act["rda"] and i % 10 == 0:
            out = rda.measure(p_t2[2], v_t2, rng)
            if out:
                alt, cva, vel, cvv = out; ins.update_altimeter(alt, np.sqrt(cva)); ins.update_velocity(vel, cvv)
        if act["vision"] and i % 50 == 0:
            ins.update_position(p_t2 + rng.normal(0, 2.0, 3), np.diag([4.0, 4.0, 1e6]))  # TRN ~2 m
        p_t = p_t2
    milestones["touchdown"] = (p_t2[2], float(np.linalg.norm(ins.position[:2] - p_t2[:2])))
    return milestones, health


def main():
    labels = ["entry_start", "blackout_exit", "parachute", "rda_on", "vision_band", "touchdown"]
    runs = [run(s) for s in range(6)]
    print("=== FULL EDL NAVIGATION (entry -> touchdown) | horizontal nav error by phase, mean of 6 ===")
    print(f"{'phase':<16}{'altitude':>12}{'horiz nav err':>16}")
    for name in labels:
        errs = [m[0][name][1] for m in runs if name in m[0]]
        alts = [m[0][name][0] for m in runs if name in m[0]]
        if errs:
            a = np.mean(alts); e = np.mean(errs)
            au = f"{a/1000:.1f} km" if a > 2000 else f"{a:.0f} m"
            print(f"{name:<16}{au:>12}{e:>15.1f}m")
    print("(IMU drifts through entry blackout -> MARCONI snaps horizontal after blackout -> RDA+vision")
    print(" refine in descent -> guidance lands. FDIR rejects IMU saturation + gated measurement outliers.)")


if __name__ == "__main__":
    main()
