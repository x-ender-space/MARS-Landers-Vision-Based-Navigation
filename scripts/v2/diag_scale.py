#!/usr/bin/env python
"""Scale check: for frames at SPICE truth, which focal-length scale best matches real vs render?"""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
from _guard import require_memory
require_memory(10)
import numpy as np
from run_lvs_benchmark import calib_from_dict
from velarya.geometry.camera import PinholeCamera
from velarya.geometry.terrain import render_view
from velarya.head_a.features import lcn_features
from velarya.head_a.render_compare import align_translation
from velarya.runtime.vision import _crop_for_view
site = sys.argv[1]
if site == "lvs":
    from velarya.bench.m2020 import load_m2020_sequence
    seq = load_m2020_sequence(sclk_fraction="decimal", width=512); cal = json.load(open("/mnt/mars-trn/v2/results/heads_summary.json"))["calibs"]
else:
    from velarya.bench.sites import load_site_sequence
    kw = {"m2020_rdcam": dict(att_latency_s=0.057), "msl_mardi": dict(time_offset_s=-2.9)}[site]
    seq = load_site_sequence(site, width=512, **kw); cal = json.load(open(f"/mnt/mars-trn/v2/results_sites/{site}_heads.json"))["calibs"]
c = calib_from_dict(cal["0"]); cam = c.camera(512)
print(site, "calibrated fov", c.fov_deg, "cam", cam.width, cam.height, round(cam.fx, 1))
scales = [0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.35, 1.5]
best_all = []
for i in np.linspace(0, len(seq.frames) - 1, 14).round().astype(int):
    f = seq.frames[i]
    if not (300 < f.agl < 6000): continue
    R = c.attitude(f.R_wc_nav); live = c.image(f.image, cam); L = lcn_features(live)[0]
    sc = []
    for s in scales:
        cs = PinholeCamera(cam.fx * s, cam.fy * s, cam.cx, cam.cy, cam.width, cam.height)
        sub = _crop_for_view(seq.terrain, cs, R, f.C_true, 0.0)
        if sub is None: sc.append(np.nan); continue
        ref = render_view(sub, cs, R, f.C_true)
        sc.append(align_translation(L, lcn_features(ref.image)[0]).peak_corr)
    b = scales[int(np.nanargmax(sc))]; best_all.append(b)
    print(f"  frame {i:3d} agl {f.agl:6.0f}  best focal scale {b:.2f}  zncc@1.0 {sc[4]:.2f}  zncc@best {np.nanmax(sc):.2f}", flush=True)
print(site, "MEDIAN best focal scale", np.median(best_all))
