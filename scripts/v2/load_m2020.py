#!/usr/bin/env python
"""Build the v2 ENU terrain cache and sanity-check the real M2020 sequence (both SCLK interpretations)."""
import sys, time
sys.path.insert(0, __import__("os").path.dirname(__file__))
from _guard import require_memory
require_memory(20)
import numpy as np
from velarya.bench.m2020 import load_m2020_sequence

for mode in ("decimal", "ticks"):
    t = time.time()
    seq = load_m2020_sequence(sclk_fraction=mode)
    agl = np.array([f.agl for f in seq.frames])
    print(f"[{mode}] frames {len(seq.frames)} agl {agl.min():.0f}-{agl.max():.0f} m  site {seq.meta['site_lon_deg']:.4f}E "
          f"{seq.meta['site_lat_deg']:.4f}N  load {time.time()-t:.0f}s", flush=True)
for lv in seq.terrain.levels:
    print(f"  level gsd {lv.gsd} m shape {lv.shape} ortho-valid {np.isfinite(lv.ortho).mean():.2f} "
          f"dem range {np.nanmin(lv.dem):.0f}..{np.nanmax(lv.dem):.0f}", flush=True)
