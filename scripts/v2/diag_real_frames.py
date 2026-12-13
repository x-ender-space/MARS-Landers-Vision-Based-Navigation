#!/usr/bin/env python
"""Visual + numeric diagnostic: real LVS frame vs v2 camera-frame render at SPICE truth (calibrated)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
from _guard import require_memory
require_memory(15)
import numpy as np
from PIL import Image
from velarya.bench.m2020 import load_m2020_sequence
from velarya.bench.calibrate import calibrate_camera, orient, resize_to
from velarya.geometry.terrain import render_view
from velarya.runtime.vision import _crop_for_view, PoseAlignHead
from velarya.head_a.features import lcn_features
from velarya.head_a.render_compare import align_translation
OUT = "/mnt/mars-trn/v2/diag"; os.makedirs(OUT, exist_ok=True)
seq = load_m2020_sequence(width=256)
cal, test = seq.split(0)
c = calibrate_camera(seq, cal, width=256, fov_grid=(75, 80, 85, 90, 95), max_frames=14)
print(json.dumps(c.to_dict()))
cam = c.camera(512); seq.camera = cam
head = PoseAlignHead(seq.terrain, cam)
pick = [i for i in np.linspace(0, len(seq.frames) - 1, 10).round().astype(int)]
for i in pick:
    f = seq.frames[i]
    R = c.attitude(f.R_wc_nav)
    sub = _crop_for_view(seq.terrain, cam, R, f.C_true, 0.0)
    if sub is None:
        print(i, "no map"); continue
    ref = render_view(sub, cam, R, f.C_true)
    live = c.image(f.image, cam)
    a = align_translation(lcn_features(live)[0], lcn_features(ref.image)[0])
    rng = np.random.default_rng(i); C0 = f.C_true + np.r_[rng.normal(0, 150, 2), rng.normal(0, 10)]
    fx = head(live, R, C0, np.diag([150.**2, 150**2, 100.]))
    err = np.linalg.norm(fx.C[:2] - f.C_true[:2]) if fx else float("nan")
    print(f"frame {i:2d} agl {f.agl:7.0f} cov {ref.coverage:.2f} gsd~{(f.agl/cam.fx):.2f}m  shift-at-truth {np.round(a.shift_xy_px,1)} "
          f"zncc {a.peak_corr:.2f} | pose-align from 150m prior: err {err:.1f} m zncc {fx.diag['zncc'] if fx else float('nan'):.2f}", flush=True)
    r = np.nan_to_num(ref.image, nan=0)
    def u8(x):
        lo, hi = np.percentile(x, [1, 99]); return (np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    Image.fromarray(np.hstack([u8(live), u8(r)])).save(f"{OUT}/pair_{i:02d}_agl{int(f.agl)}.png")
