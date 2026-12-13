#!/usr/bin/env python
"""Decompose real-frame pose-align error on the CAL fold: start-at-truth bias, seed-only, full."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from _guard import require_memory
require_memory(15)
import numpy as np
from velarya.bench.m2020 import load_m2020_sequence
from velarya.bench.calibrate import calibrate_camera
from velarya.geometry.terrain import render_view
from velarya.geometry.se3 import log_so3
from velarya.head_a.features import lcn_features
from velarya.head_a.pose_align import PoseAlignConfig, PosePrior, align_pose, translation_seeds
from velarya.runtime.vision import _crop_for_view
seq = load_m2020_sequence(width=256)
cal, test = seq.split(0)
c = calibrate_camera(seq, cal, width=256, fov_grid=(80, 85, 90), max_frames=14)
cam = c.camera(512); seq.camera = cam
idx = [i for i in cal if 150 < seq.frames[i].agl < 7000][::2]
for i in idx:
    f = seq.frames[i]; R = c.attitude(f.R_wc_nav); live = c.image(f.image, cam)
    rng = np.random.default_rng(i); C0 = f.C_true + np.r_[rng.normal(0, 150, 2), 0]
    out = []
    for name, Cs, search, srot in (("truth", f.C_true, False, 0.3), ("prior", C0, True, 0.3), ("prior_rot3", C0, True, 3.0), ("prior_rot0.05", C0, True, 0.05)):
        sub = _crop_for_view(seq.terrain, cam, R, Cs, 500); ref = render_view(sub, cam, R, Cs)
        if name == "prior":
            sds = translation_seeds(lcn_features(live), ref, lcn_features(ref.image), R); sd = sds[0] if sds else None
            out.append(f"seed {np.linalg.norm(sd[:2]-f.C_true[:2]) if sd is not None else np.nan:6.1f}")
        pr = PosePrior(R, Cs, np.full(3, np.radians(srot)), np.diag([150.**2, 150**2, 100.]))
        res = align_pose(live, ref, pr, cfg=PoseAlignConfig(search=search))
        if res is None: out.append(f"{name}: None"); continue
        e = res.C[:2] - f.C_true[:2]; s = np.sqrt(np.diag(res.cov_pos)[:2])
        out.append(f"{name} err {np.linalg.norm(e):6.1f} sig {s.max():5.1f} dR {np.degrees(np.linalg.norm(log_so3(R.T@res.R_wc))):.2f}deg z {res.zncc:.2f}")
    print(f"agl {f.agl:6.0f} gsd {f.agl/cam.fx:5.2f} | " + " | ".join(out), flush=True)
