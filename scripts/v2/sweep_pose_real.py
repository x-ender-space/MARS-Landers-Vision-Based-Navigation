#!/usr/bin/env python
"""Tune pose-align appearance settings on the CALIBRATION fold only (test fold untouched)."""
import os, sys, json, time, itertools
sys.path.insert(0, os.path.dirname(__file__))
from _guard import require_memory
require_memory(15)
import numpy as np
from functools import partial
from velarya.bench.m2020 import load_m2020_sequence
from velarya.bench.calibrate import calibrate_camera
from velarya.bench.runner import run_single_frame, summarize
from velarya.runtime.vision import PoseAlignHead
from velarya.head_a import features as F
seq = load_m2020_sequence(width=256)
cal, test = seq.split(0)
c = calibrate_camera(seq, cal, width=256, fov_grid=(80, 85, 90), max_frames=14)
cam = c.camera(512); seq.camera = cam
idx = [i for i in cal if 150 < seq.frames[i].agl < 7000][::2]
print("tuning frames", len(idx), flush=True)
for feat, sig, blur in itertools.product(["lcn", "grad"], [4.0, 8.0, 16.0], [1.0, 2.0]):
    fn = partial(F.FEATURES[feat], sigma=sig, pre_blur=blur)
    F.FEATURES["_tune"] = fn
    head = PoseAlignHead(seq.terrain, cam, features="_tune", min_zncc=0.0)
    t = time.time()
    m = summarize(run_single_frame(seq, head, idx, c, prior_sigma_h=150, seeds=1))
    print(f"{feat:4s} sig {sig:4.0f} blur {blur:.0f}: fix {m['fix_rate']:.2f} med {m.get('median_m', np.nan):7.1f} "
          f"p90 {m.get('p90_m', np.nan):7.1f} <25 {m.get('frac_lt25', np.nan):.2f} cw {m['confident_wrong_rate']:.2f} "
          f"NEES {m['nees_h_mean']:.1f} ({time.time()-t:.0f}s)", flush=True)
