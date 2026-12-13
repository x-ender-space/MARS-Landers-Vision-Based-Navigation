#!/usr/bin/env python
"""Camera-clock latency: are per-frame rotation residuals ∝ angular rate (δθ ≈ ω·dt)? Calibration fold only."""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
from _guard import require_memory
require_memory(15)
import numpy as np, spiceypy as sp
from velarya.bench.sites import load_site_sequence
from velarya.bench.calibrate import calibrate_camera
from velarya.geometry.se3 import log_so3
from velarya.geometry.terrain import render_view
from velarya.head_a.pose_align import PoseAlignConfig, PosePrior, align_pose
from velarya.runtime.vision import _crop_for_view
site = sys.argv[1]; frame_name = {"m2020_rdcam": "M2020_ROVER", "msl_mardi": "MSL_MARDI"}[site]
seq = load_site_sequence(site, width=256)
cal, test = seq.split(0)
c = calibrate_camera(seq, cal, width=256, fov_grid=tuple(json.loads(sys.argv[2])), max_frames=14)
cam = c.camera(512); seq.camera = cam
print(json.dumps(c.to_dict()))
res, om = [], []
for i in cal:
    f = seq.frames[i]
    if not (150 < f.agl < 7000): continue
    R0 = c.attitude(f.R_wc_nav); sub = _crop_for_view(seq.terrain, cam, R0, f.C_true, 0.0)
    if sub is None: continue
    ref = render_view(sub, cam, R0, f.C_true)
    r = align_pose(c.image(f.image, cam), ref, PosePrior(R0, f.C_true, np.full(3, np.radians(5.0)), np.eye(3) * 0.25),
                   cfg=PoseAlignConfig(search=False, levels=(4, 2, 1)))
    if r is None or r.zncc < 0.1: continue
    et = f.meta["et"]; h = 0.05
    Ra = np.asarray(sp.pxform("IAU_MARS", frame_name, et - h)).T; Rb = np.asarray(sp.pxform("IAU_MARS", frame_name, et + h)).T
    w_body = log_so3(Ra.T @ Rb) / (2 * h)  # rad/s in the attitude frame
    w_cam = (c.R_mount.T @ w_body)  # camera frame (mount is camera->attitude-frame correction)
    res.append(log_so3(R0.T @ r.R_wc)); om.append(w_cam)
res, om = np.array(res), np.array(om)
dt = float(np.sum(res * om) / np.sum(om * om))
before = np.degrees(np.median(np.linalg.norm(res, axis=1)))
after = np.degrees(np.median(np.linalg.norm(res - dt * om, axis=1)))
print(f"{site}: frames {len(res)}  |ω| median {np.degrees(np.median(np.linalg.norm(om,axis=1))):.2f} deg/s  "
      f"latency fit dt = {dt*1000:+.0f} ms  rot residual median {before:.3f} -> {after:.3f} deg  corr {np.corrcoef(res.ravel(), om.ravel())[0,1]:.2f}")
