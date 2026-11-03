#!/usr/bin/env python
"""FM v3 diagnostic: on real frames, how many matches does each matcher return and how many are correct?

For each frame: reference rendered at a 150 m-offset prior; matches mapped to 3-D through the reference;
correctness = reprojection error of the matched 3-D point into the live frame at the (refined) true
pose. Compares fm3 against LoFTR on the same pairs, and reports fm3 at several confidence thresholds."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from _guard import require_memory  # noqa: E402

require_memory(15)
import numpy as np  # noqa: E402

from train_fm3 import load_site  # noqa: E402
from velarya.geometry.terrain import render_view  # noqa: E402
from velarya.matching import get_matcher  # noqa: E402
from velarya.runtime.vision import _crop_for_view  # noqa: E402

site, ck = sys.argv[1], sys.argv[2]
seq, c, _ = load_site(site, selection="selected")
cam = seq.camera
ms = {"loftr": get_matcher("loftr")}
if "loftr" in os.path.basename(ck):
    for mc in (0.3, 0.1, 0.02):
        ms[f"loftrFT@{mc}"] = get_matcher("loftr", ckpt=ck, min_conf=mc)
else:
    for thr in (0.05, 0.01, 0.002):
        ms[f"fm3@{thr}"] = get_matcher("fm3", ckpt=ck, thr=thr)
idx = [i for i, f in enumerate(seq.frames) if 300 < f.agl < 4000][::8][:12]
agg = {k: [] for k in ms}
for i in idx:
    f = seq.frames[i]
    R = c.attitude(f.R_wc_nav)
    live = c.image(f.image, cam)
    rng = np.random.default_rng(i)
    C0 = f.C_true + np.r_[rng.normal(0, 150, 2), 0]
    sub = _crop_for_view(seq.terrain, cam, R, C0, 400)
    ref = render_view(sub, cam, R, C0)
    for k, m in ms.items():
        mt = m.match(np.nan_to_num(live, nan=float(np.nanmean(live))), np.nan_to_num(ref.image), ref.valid)
        if len(mt) == 0:
            agg[k].append((0, 0.0))
            continue
        rc = np.clip(np.round(mt.uv_ref).astype(int), 0, [cam.width - 1, cam.height - 1])
        ok = ref.valid[rc[:, 1], rc[:, 0]]
        X = ref.points[rc[ok, 1], rc[ok, 0]]
        uv_true, _ = cam.project((X - f.C_true) @ R)
        err = np.linalg.norm(uv_true - mt.uv_live[ok], axis=1)
        agg[k].append((len(mt), float(np.mean(err < 8)) if len(err) else 0.0))
    print(f"frame {i} agl {f.agl:5.0f} | " + " | ".join(f"{k}: n={agg[k][-1][0]} ok8={agg[k][-1][1]:.2f}" for k in ms), flush=True)
for k, v in agg.items():
    n = np.array([a for a, _ in v])
    p = np.array([b for _, b in v])
    print(f"SUMMARY {k:10s} median matches {np.median(n):6.0f}  mean correct(<8px) {p.mean():.2f}", flush=True)
