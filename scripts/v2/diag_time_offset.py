#!/usr/bin/env python
"""Is the ~16 m start-at-truth floor a constant camera-clock latency? Fit dt on the CAL fold."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from _guard import require_memory
require_memory(15)
import numpy as np
from velarya.bench.m2020 import load_m2020_sequence
from velarya.bench.calibrate import calibrate_camera
from velarya.geometry.terrain import render_view
from velarya.head_a.features import FEATURES
from velarya.head_a.pose_align import PoseAlignConfig, PosePrior, align_pose
from velarya.runtime.vision import _crop_for_view
from functools import partial
seq = load_m2020_sequence(width=256)
cal, test = seq.split(0)
c = calibrate_camera(seq, cal, width=256, fov_grid=(80, 85, 90), max_frames=14)
cam = c.camera(512); seq.camera = cam
feat = partial(FEATURES["lcn"], sigma=16.0, pre_blur=1.0)
t_tr, P = seq.t_truth, seq.P_truth
def Pt(t): return np.array([np.interp(t, t_tr, P[:, k]) for k in range(3)])
rows = []
for i in cal:
    f = seq.frames[i]
    if not (150 < f.agl < 7000): continue
    R = c.attitude(f.R_wc_nav); live = c.image(f.image, cam)
    sub = _crop_for_view(seq.terrain, cam, R, f.C_true, 300); ref = render_view(sub, cam, R, f.C_true)
    res = align_pose(live, ref, PosePrior(R, f.C_true, np.full(3, np.radians(0.3)), np.diag([150.**2, 150**2, 100.])),
                     features=feat, cfg=PoseAlignConfig(search=False))
    if res is None: continue
    rows.append((f.t, f.agl, res.C, f.agl / cam.fx))
best = None
for dt in np.arange(-1.5, 1.51, 0.05):
    e = np.array([np.linalg.norm(C[:2] - Pt(t + dt)[:2]) for t, a, C, g in rows])
    if best is None or np.median(e) < best[1]: best = (dt, np.median(e), e)
e0 = np.array([np.linalg.norm(C[:2] - Pt(t)[:2]) for t, a, C, g in rows])
print(f"frames {len(rows)}  median err @dt=0: {np.median(e0):.1f} m  | best dt {best[0]:+.2f}s -> median {best[1]:.1f} m")
V = np.gradient(P, t_tr, axis=0)
for (t, a, C, g), x0, x1 in zip(rows, e0, best[2]):
    d = C[:2] - Pt(t)[:2]; v = V[np.searchsorted(t_tr, t), :2]
    print(f"agl {a:6.0f} gsd {g:5.2f} err0 {x0:6.1f} errdt {x1:6.1f}  resid·v̂ {d@v/np.linalg.norm(v):7.1f}  |v_h| {np.linalg.norm(v):5.1f} m/s")
