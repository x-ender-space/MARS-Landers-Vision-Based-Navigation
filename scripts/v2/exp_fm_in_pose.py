#!/usr/bin/env python
"""Experiment A — FM patch tokens as feature-metric channels inside the v3 pose solver (real LVS frames).

Per fold: camera calibration from the main benchmark (heads_summary.json), PCA basis + noise floor fit on
the CALIBRATION half only, scored on the held-out half (150 m prior, 3 seeds) exactly like lvs/heads/*.
Variants: Mars-FM RC tokens, CLAY tokens, each alone and stacked with the LCN channel.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from _guard import require_memory  # noqa: E402

require_memory(20)

import numpy as np  # noqa: E402

from run_lvs_benchmark import OUT, W, calib_from_dict, log, save  # noqa: E402
from velarya.bench.calibrate import fit_noise_floor  # noqa: E402
from velarya.bench.m2020 import load_m2020_sequence  # noqa: E402
from velarya.bench.runner import FrameResult, run_single_frame, summarize  # noqa: E402
from velarya.fm.dense import FrozenViT  # noqa: E402
from velarya.fm.dense_features import fit_pca_features  # noqa: E402
from velarya.geometry.terrain import render_view  # noqa: E402
from velarya.registry import RunRecord, record_run  # noqa: E402
from velarya.runtime.vision import NoiseFloorHead, PoseAlignHead, _crop_for_view  # noqa: E402


def pca_images(seq, idx, c, n=12):
    ims = []
    sel = [i for i in idx if 150 < seq.frames[i].agl < 7000]
    for i in sel[:: max(1, len(sel) // n)][:n]:
        f = seq.frames[i]
        R = c.attitude(f.R_wc_nav)
        ims.append(c.image(f.image, seq.camera))
        sub = _crop_for_view(seq.terrain, seq.camera, R, f.C_true, 0.0)
        if sub is not None:
            ims.append(render_view(sub, seq.camera, R, f.C_true).image)
    return ims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--prior", type=float, default=150.0)
    ap.add_argument("--models", default="rc,clay")
    ap.add_argument("--tag", default="")
    ap.add_argument("--adapter", default=None, help="path to a fine-tuned adapter (.pt) applied to RC tokens")
    args = ap.parse_args()
    calibs = json.load(open(os.path.join(OUT, "heads_summary.json")))["calibs"]
    vits = {m: FrozenViT.load(m) for m in args.models.split(",")}
    adapter = None
    if args.adapter:
        from velarya.fm.adapter import load_adapter

        adapter = load_adapter(args.adapter, vits["rc"].device)
    rows: dict[str, list] = {}
    for fold in (0, 1):
        seq = load_m2020_sequence(sclk_fraction="decimal", width=W)
        cal, test = seq.split(fold)
        c = calib_from_dict(calibs[str(fold)] if str(fold) in calibs else calibs[fold])
        seq.camera = c.camera(W)
        ims = pca_images(seq, cal, c)
        heads = {}
        for m, vit in vits.items():
            for with_lcn in (False, True):
                fn = fit_pca_features(vit, ims, k=args.k, with_lcn=with_lcn)
                if adapter is not None and m == "rc":
                    fn.adapter = adapter
                    fn.scale = np.ones(adapter.k, np.float32)
                name = f"pose_{'lcn_' if with_lcn else ''}fm{m}{args.tag}"
                heads[name] = PoseAlignHead(seq.terrain, seq.camera, feature_fn=fn, name=name)
        for name, head in heads.items():
            t = time.time()
            sm, sp, _ = fit_noise_floor(seq, cal, c, head, prior_sigma_h=args.prior)
            h = NoiseFloorHead(head, sm, sp, seq.camera.fx)
            rs = run_single_frame(seq, h, test, c, prior_sigma_h=args.prior, seeds=args.seeds)
            rows.setdefault(name, []).extend([r.__dict__ for r in rs])
            m = summarize(rs)
            log(f"[fm-in-pose fold {fold}] {name:18s} fix {m['fix_rate']:.2f} med {m.get('median_m', np.nan):6.1f} "
                f"p90 {m.get('p90_m', np.nan):6.1f} <25 {m.get('frac_lt25', np.nan):.2f} cw {m['confident_wrong_rate']:.2f} "
                f"floor ({sm:.1f} m, {sp:.2f} px) ({time.time()-t:.0f}s)")
    out = {}
    for name, rr in rows.items():
        m = summarize([FrameResult(**r) for r in rr])
        out[name] = m
        log(f"[fm-in-pose POOLED] {name:18s} fix {m['fix_rate']:.2f} med {m.get('median_m', np.nan):6.1f} "
            f"p90 {m.get('p90_m', np.nan):6.1f} <10 {m.get('frac_lt10', np.nan):.2f} <25 {m.get('frac_lt25', np.nan):.2f} "
            f"cw {m['confident_wrong_rate']:.2f} NEESmed {m['nees_h_median']:.2f}")
        record_run(RunRecord(f"lvs/heads/{name}", m, config={"k": args.k, "prior": args.prior, "seeds": args.seeds,
                                                              "adapter": args.adapter},
                             notes="FM tokens (PCA fit on cal fold) as pose-align channels; real LVS vs SPICE"))
    save(f"fm_in_pose{args.tag}_rows.json", rows)
    save(f"fm_in_pose{args.tag}_summary.json", out)
    log("DONE")


if __name__ == "__main__":
    main()
