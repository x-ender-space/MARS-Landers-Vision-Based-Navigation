#!/usr/bin/env python
"""Capabilities demo — animate the navigation CORRECTING itself during a Mars powered descent.

One representative descent (2.5 km -> touchdown) logged step-by-step, then animated as a 3-panel MP4:
  * top-down map: truth path vs INS estimate, live 3-sigma uncertainty ellipse, sensor-fix markers, aimpoint;
  * nav error vs altitude: the estimate drifts on IMU alone, each vision/MARCONI/radar fix snaps it back;
  * uncertainty + altitude vs time: the 3-sigma position uncertainty collapses as fixes arrive.
The fixes are deliberately sparse so the drift-then-correct behaviour is visible (the flight cadence is
denser). Pure package code (ErrorStateINS + guidance + propulsion) + matplotlib. Writes navigation_demo.mp4."""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import imageio.v2 as imageio
from velarya.estimator.ins import MARS_G, ErrorStateINS, IMUNoise, quat_to_rot
from velarya.landing.guidance import zem_zev_accel, landing_ellipse
from velarya.landing.propulsion import Propulsion

OUT = "/mnt/mars-trn/corpus/navigation_demo.mp4"
G = np.array([0.0, 0.0, -MARS_G])
rng = np.random.default_rng(7)


def _qmul(a, b):
    aw, ax, ay, az = a; bw, bx, by, bz = b
    return np.array([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw])


# ---- run one descent, logging truth / estimate / covariance / fix events ----
p_t = np.array([180.0, -140.0, 2500.0])          # true handover state (offset from aimpoint at origin)
v_t = np.array([6.0, -4.0, -92.0]); q_t = np.array([1.0, 0, 0, 0]); w_body = np.array([0.0005, -0.0003, 0.0002])
ba = np.array([0.03, -0.02, 0.04]); bg = np.array([8e-4, -5e-4, 6e-4])
prop = Propulsion(1100.0, 420.0, 220.0, 16000.0)
aim = np.array([0.0, 0.0])
ins = ErrorStateINS(p=p_t + np.array([120.0, -90.0, 25.0]), v=v_t + np.array([3.0, -2.5, 2.0]), q=q_t.copy(),
                    P=np.diag([140.0**2]*2 + [25.0**2] + [4.0**2]*3 + [0.03**2]*3 + [0.04**2]*3 + [1e-3**2]*3),
                    noise=IMUNoise(0.02, 0.0015))
dt = 0.05
tgo0 = 2.0 * ins.position[2] / max(-ins.velocity[2], 5.0); nstep = int((tgo0 + 25.0) / dt)
log = {k: [] for k in ("t", "alt", "tp", "ep", "unc", "fix")}
VIS_EVERY = int(3.0/dt); MAR_EVERY = int(4.5/dt)       # sparse so drift-then-correct is visible
for i in range(nstep):
    tgo = max(tgo0 - i*dt, 1.5)
    a_cmd = zem_zev_accel(ins.position, ins.velocity, np.array([aim[0], aim[1], 0.0]), tgo, G)
    if ins.position[2] < 30.0:
        a_cmd[2] = MARS_G + 2.0*(-1.2 - ins.velocity[2]); a_cmd[:2] = -2.2*ins.velocity[:2] - 0.8*(ins.position[:2]-aim)
    a_cmd[2] = np.clip(a_cmd[2], -2, 9); a_cmd[:2] = np.clip(a_cmd[:2], -4, 4)
    a_del, info = prop.apply(a_cmd, dt)
    a_true = a_del + G + rng.normal(0, 0.02, 3)
    v_t = v_t + a_true*dt; p_t = p_t + v_t*dt
    if p_t[2] <= 1.5: break
    f_body = quat_to_rot(q_t).T @ a_del + ba + rng.normal(0, 0.02, 3)
    ins.predict(f_body, w_body + bg + rng.normal(0, 0.0015, 3), dt)
    fix = None
    if i and i % int(0.2/dt) == 0 and p_t[2] < 4000:
        ins.update_velocity(v_t + rng.normal(0, 0.1, 3), np.eye(3)*0.1**2)     # radar Doppler (freq)
        ins.update_altimeter(p_t[2] + rng.normal(0, 1.0), 1.0)
    if i and i % MAR_EVERY == 0:
        ins.update_position(np.array([p_t[0]+rng.normal(0, 80), p_t[1]+rng.normal(0, 80), ins.position[2]]),
                            np.diag([80**2, 80**2, 1e8])); fix = "MARCONI"
    if i and i % VIS_EVERY == 0 and 200 < p_t[2] < 4000:
        ins.update_position(np.array([p_t[0]+rng.normal(0, 2), p_t[1]+rng.normal(0, 2), ins.position[2]]),
                            np.diag([2**2, 2**2, 1e6])); fix = "VISION"
    maj, mino, _ = landing_ellipse(ins.P[:2, :2], n_sigma=3.0)
    log["t"].append(i*dt); log["alt"].append(p_t[2]); log["tp"].append(p_t[:2].copy())
    log["ep"].append(ins.position[:2].copy()); log["unc"].append(0.5*(maj+mino)); log["fix"].append(fix)

T = np.array(log["t"]); ALT = np.array(log["alt"]); TP = np.array(log["tp"]); EP = np.array(log["ep"])
UNC = np.array(log["unc"]); ERR = np.linalg.norm(EP - TP, axis=1)
print(f"descent logged: {len(T)} steps, final miss {np.linalg.norm(TP[-1]-aim):.1f} m, "
      f"final nav err {ERR[-1]:.2f} m, touchdown speed {np.linalg.norm(v_t):.2f} m/s")

# ---- animate ----
frames_idx = list(range(0, len(T), 5)) + [len(T)-1]
W, Hgt = 1280, 480; writer = imageio.get_writer(OUT, fps=18, codec="libx264", quality=8, macro_block_size=None)
for n, fi in enumerate(frames_idx):
    fig, (axm, axe, axu) = plt.subplots(1, 3, figsize=(W/100, Hgt/100), dpi=100)
    fig.suptitle("Mars TRN — navigation correcting itself during powered descent", fontsize=12, fontweight="bold")
    # map
    axm.plot(TP[:fi+1, 0], TP[:fi+1, 1], "-", color="#2ca02c", lw=1.6, label="truth")
    axm.plot(EP[:fi+1, 0], EP[:fi+1, 1], "-", color="#d62728", lw=1.2, label="INS estimate")
    axm.plot(0, 0, "k*", ms=13, label="aimpoint")
    for j in range(fi+1):
        if log["fix"][j] == "VISION": axm.plot(TP[j, 0], TP[j, 1], "o", mfc="none", mec="#1f77b4", ms=5, mew=1.2)
        elif log["fix"][j] == "MARCONI": axm.plot(TP[j, 0], TP[j, 1], "x", color="#ff7f0e", ms=5, mew=1.2)
    maj, mino, ang = landing_ellipse(np.diag([UNC[fi]**2, UNC[fi]**2]), n_sigma=3.0)
    axm.add_patch(Ellipse(EP[fi], 2*UNC[fi], 2*UNC[fi], angle=0, fill=False, ec="#d62728", ls="--", lw=1, alpha=0.7))
    axm.plot(TP[fi, 0], TP[fi, 1], "o", color="#2ca02c", ms=7); axm.plot(EP[fi, 0], EP[fi, 1], "o", color="#d62728", ms=6)
    axm.set_xlim(-260, 260); axm.set_ylim(-260, 260); axm.set_aspect("equal"); axm.grid(alpha=0.25)
    axm.set_xlabel("East (m)"); axm.set_ylabel("North (m)"); axm.legend(loc="upper right", fontsize=7)
    axm.set_title(f"map  ·  AGL {ALT[fi]:5.0f} m", fontsize=9)
    # error vs altitude
    axe.plot(ERR[:fi+1], ALT[:fi+1], "-", color="#d62728", lw=1.4)
    axe.plot(ERR[fi], ALT[fi], "o", color="#d62728", ms=6)
    for j in range(fi+1):
        if log["fix"][j] == "VISION": axe.plot(ERR[j], ALT[j], "o", mfc="none", mec="#1f77b4", ms=4, mew=1)
    axe.invert_yaxis(); axe.set_xlim(0, max(ERR.max()*1.05, 5)); axe.grid(alpha=0.25)
    axe.set_xlabel("horizontal nav error (m)"); axe.set_ylabel("altitude (m)")
    axe.set_title(f"error = {ERR[fi]:5.1f} m", fontsize=9)
    # uncertainty + altitude vs time
    axu.plot(T[:fi+1], UNC[:fi+1], "-", color="#9467bd", lw=1.4, label="3σ pos. uncertainty (m)")
    axu.plot(T[fi], UNC[fi], "o", color="#9467bd", ms=6)
    axu.set_xlim(0, T[-1]); axu.set_ylim(0, max(UNC.max()*1.05, 5)); axu.grid(alpha=0.25)
    axu.set_xlabel("time (s)"); axu.set_ylabel("3σ uncertainty (m)")
    axu.set_title(f"uncertainty = {UNC[fi]:4.1f} m", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.canvas.draw(); buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))[..., :3]
    writer.append_data(buf); plt.close(fig)
# hold the final frame
for _ in range(18): writer.append_data(buf)
writer.close()
print("saved", OUT, os.path.getsize(OUT), "bytes")
