#!/usr/bin/env python
"""Global image-time offset for a site: maximise real-vs-render agreement over dt (calibration fold only)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
from _guard import require_memory
require_memory(15)
import numpy as np
from velarya.bench.sites import load_site_sequence
from velarya.bench.calibrate import calibrate_camera
site = sys.argv[1]
dts = [float(x) for x in sys.argv[2].split(",")]
fovs = tuple(json.loads(sys.argv[3]))
lo, hi = float(sys.argv[4]), float(sys.argv[5])
res = []
for dt in dts:
    seq = load_site_sequence(site, width=256, time_offset_s=dt)
    cal, _ = seq.split(0)
    sel = [i for i in cal if lo < seq.frames[i].agl < hi]
    if len(sel) < 4:
        print(f"dt {dt:+.1f}: too few frames ({len(sel)})", flush=True); continue
    c = calibrate_camera(seq, sel, width=256, fov_grid=fovs, max_frames=12)
    z = [e for e in c.log if e.get("stage") == "mount"]
    res.append((dt, c.score, z[-1]["zncc"] if z else float("nan"), c.fov_deg, c.rot90, c.flip))
    print(f"dt {dt:+5.1f}s  score {c.score:.3f}  mount-zncc {res[-1][2]:.3f}  fov {c.fov_deg}  rot90 {c.rot90} flip {c.flip}  n {len(sel)}", flush=True)
if res:
    b = max(res, key=lambda r: r[1])
    print(f"BEST dt {b[0]:+.1f}s score {b[1]:.3f}")
