#!/usr/bin/env python
"""Real-descent benchmark on additional sites/cameras (M2020 RDCAM @ Jezero, MSL MARDI @ Gale).

Same protocol as run_lvs_benchmark.py: 2-fold camera self-calibration, fitted noise floors on the
calibration half, held-out single-frame scoring (150 m prior), INS replay. ``--stage diag`` first writes
real-vs-render pairs at SPICE truth so the geometry can be checked by eye before any number is trusted.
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
from PIL import Image  # noqa: E402

from velarya.bench.calibrate import calibrate_camera, estimate_mount, fit_noise_floor, refine_fov  # noqa: E402
from velarya.bench.runner import FrameResult, SequenceConfig, run_sequence, run_single_frame, summarize  # noqa: E402
from velarya.bench.sites import load_site_sequence  # noqa: E402
from velarya.geometry.terrain import render_view  # noqa: E402
from velarya.head_a.features import lcn_features  # noqa: E402
from velarya.head_a.render_compare import align_translation  # noqa: E402
from velarya.matching import available_matchers, get_matcher  # noqa: E402
from velarya.registry import RunRecord, record_run  # noqa: E402
from velarya.runtime.vision import MatcherHead, NoiseFloorHead, PoseAlignHead, _crop_for_view  # noqa: E402

OUT = "/mnt/mars-trn/v2/results_sites"
os.makedirs(OUT, exist_ok=True)
W_CAL, W = 256, 512


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def calibrate(seq, idx, fovs):
    native = seq.meta.get("native_camera")
    if native is not None:  # exact camera model from the product label: only the residual mount is fitted
        from velarya.bench.calibrate import CameraCalibration

        c = CameraCalibration(float(np.degrees(2 * np.arctan(native.width / 2 / native.fx))), 0, False,
                              aspect=native.height / native.width, fixed=native)
        seq.camera = c.camera(W)
        sel = [i for i in idx if 150 < seq.frames[i].agl < 7000]
        R_m, z, n = estimate_mount(seq, sel, seq.camera, 0, False, c.R_mount, iters=2)
        c.R_mount = R_m
        c.log.append({"stage": "mount_fullres", "n": n, "zncc": z})
        return c
    c = calibrate_camera(seq, idx, width=W_CAL, fov_grid=fovs, max_frames=14)
    c = refine_fov(seq, idx, c, W)
    seq.camera = c.camera(W)
    sel = [i for i in idx if 150 < seq.frames[i].agl < 7000]
    R_m, z, n = estimate_mount(seq, sel, seq.camera, c.rot90, c.flip, c.R_mount, iters=2)
    c.R_mount = R_m
    c.log.append({"stage": "mount_fullres", "n": n, "zncc": z})
    return c


def u8(x):
    x = np.nan_to_num(x, nan=float(np.nanmean(x)))
    lo, hi = np.percentile(x, [1, 99])
    return (np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def stage_diag(site, seq, fovs):
    cal, _ = seq.split(0)
    c = calibrate(seq, cal, fovs)
    log(f"[{site}] calib {json.dumps(c.to_dict())}")
    cam = seq.camera
    d = f"{OUT}/{site}_diag"
    os.makedirs(d, exist_ok=True)
    for i in np.linspace(0, len(seq.frames) - 1, 10).round().astype(int):
        f = seq.frames[i]
        R = c.attitude(f.R_wc_nav)
        sub = _crop_for_view(seq.terrain, cam, R, f.C_true, 0.0)
        if sub is None:
            log(f"  frame {i} agl {f.agl:.0f}: off map")
            continue
        ref = render_view(sub, cam, R, f.C_true)
        live = c.image(f.image, cam)
        a = align_translation(lcn_features(live)[0], lcn_features(ref.image)[0])
        log(f"  frame {i:3d} agl {f.agl:7.0f} cov {ref.coverage:.2f} shift-at-truth {np.round(a.shift_xy_px, 1)} zncc {a.peak_corr:.2f}")
        Image.fromarray(np.hstack([u8(live), u8(ref.image)])).save(f"{d}/pair_{i:03d}_agl{int(f.agl)}.png")
    return c


def stage_heads(site, args, fovs):
    rows, calibs = {}, {}
    for fold in (0, 1):
        seq = load_site_sequence(site, width=W, stride=args.stride, att_latency_s=args.att_latency, time_offset_s=args.time_offset)
        cal, test = seq.split(fold)
        c = calibrate(seq, cal, fovs)
        calibs[fold] = c.to_dict()
        log(f"[{site} fold {fold}] {len(seq.frames)} frames, calib {json.dumps(c.to_dict())}")
        sr = np.radians(args.sigma_rot)
        heads = {"pose_lcn": PoseAlignHead(seq.terrain, seq.camera, name="pose_align_lcn", sigma_rot_rad=sr),
                 "pose_grad": PoseAlignHead(seq.terrain, seq.camera, features="grad", name="pose_align_grad", sigma_rot_rad=sr)}
        av = available_matchers()
        for m in ("sift", "loftr"):
            if av.get(m):
                heads[f"match_{m}"] = MatcherHead(seq.terrain, seq.camera, get_matcher(m))
        for name, h in heads.items():
            t = time.time()
            sm, sp, _ = fit_noise_floor(seq, cal, c, h, prior_sigma_h=args.prior)
            hf = NoiseFloorHead(h, sm, sp, seq.camera.fx)
            rs = run_single_frame(seq, hf, test, c, prior_sigma_h=args.prior, seeds=args.seeds)
            rows.setdefault(name, []).extend([r.__dict__ for r in rs])
            calibs.setdefault(f"floors_{fold}", {})[name] = (sm, sp)
            m = summarize(rs)
            log(f"[{site} fold {fold}] {name:12s} fix {m['fix_rate']:.2f} med {m.get('median_m', np.nan):7.1f} "
                f"p90 {m.get('p90_m', np.nan):7.1f} <25 {m.get('frac_lt25', np.nan):.2f} cw {m['confident_wrong_rate']:.2f} "
                f"({time.time()-t:.0f}s)")
    summ = {}
    for name, rr in rows.items():
        m = summarize([FrameResult(**r) for r in rr])
        summ[name] = m
        log(f"[{site} POOLED] {name:12s} n {m['n_trials']} fix {m['fix_rate']:.2f} med {m.get('median_m', np.nan):7.1f} "
            f"p90 {m.get('p90_m', np.nan):7.1f} <10 {m.get('frac_lt10', np.nan):.2f} <25 {m.get('frac_lt25', np.nan):.2f} "
            f"cw {m['confident_wrong_rate']:.2f} NEESmed {m['nees_h_median']:.2f} | by-alt "
            + " ".join(f"{k}:{v.get('median_m', float('nan')):.0f}" for k, v in m["by_altitude"].items()))
        record_run(RunRecord(f"{site}/heads/{name}", m, config={"prior": args.prior, "seeds": args.seeds, "calibs": calibs}))
    json.dump({"summary": summ, "calibs": calibs}, open(f"{OUT}/{site}_heads.json", "w"), indent=1, default=str)
    json.dump(rows, open(f"{OUT}/{site}_rows.json", "w"), default=str)
    return summ, calibs


def stage_sequence(site, args, fovs, calibs):
    from run_lvs_benchmark import calib_from_dict

    seq = load_site_sequence(site, width=W, stride=args.stride, att_latency_s=args.att_latency, time_offset_s=args.time_offset)
    c = calib_from_dict(calibs[0] if 0 in calibs else calibs["0"])
    seq.camera = c.camera(W)
    out = {}
    if args.seq_head.startswith("match_"):
        hd = MatcherHead(seq.terrain, seq.camera, get_matcher(args.seq_head[6:]))
    else:
        hd = PoseAlignHead(seq.terrain, seq.camera, sigma_rot_rad=np.radians(args.sigma_rot),
                           features="grad" if args.seq_head == "pose_grad" else "lcn")
    fl = (calibs.get("floors_0") or {}).get(args.seq_head) or (10.0, 1.0)
    for name, h in ((args.seq_head, NoiseFloorHead(hd, fl[0], fl[1], seq.camera.fx)),
                    ("none", None)):
        rs = [run_sequence(seq, h, c, SequenceConfig(seed=s, map_tie_sigma_m=args.map_tie)) for s in range(args.seq_seeds)]
        agg = {k: float(np.median([r[k] for r in rs])) for k in rs[0] if k != "track"}
        out[name] = agg
        log(f"[{site} sequence] {name:9s} terminal med {agg['terminal_median_m']:.1f} m final {agg['final_err_h_m']:.1f} m "
            f"(σ {agg['final_sigma_h_m']:.1f}, NEES {agg['terminal_nees_h_mean']:.1f}) vision {agg['vision_accepted']:.0f}/"
            f"{agg['vision_attempts']:.0f}")
        record_run(RunRecord(f"{site}/sequence/{name}", agg, config={"seeds": args.seq_seeds, "map_tie": args.map_tie}))
    json.dump(out, open(f"{OUT}/{site}_sequence.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True, choices=["m2020_rdcam", "msl_mardi"])
    ap.add_argument("--stage", default="diag,heads,sequence")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--prior", type=float, default=150.0)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seq-seeds", type=int, default=3)
    ap.add_argument("--map-tie", type=float, default=10.0)
    ap.add_argument("--att-latency", type=float, default=0.0, help="camera-clock latency (s), fit by diag_latency.py on the cal fold")
    ap.add_argument("--seq-head", default="pose_lcn")
    ap.add_argument("--time-offset", type=float, default=0.0, help="image-time vs SPICE offset (s), from diag_time_offset_site.py")
    ap.add_argument("--sigma-rot", type=float, default=0.3, help="attitude prior 1σ (deg)")
    args = ap.parse_args()
    fovs = {"m2020_rdcam": (25, 30, 35, 40, 45, 50, 60, 70), "msl_mardi": (74, 76, 78, 80, 82)}[args.site]
    st = args.stage.split(",")
    if "diag" in st:
        stage_diag(args.site, load_site_sequence(args.site, width=W, stride=args.stride, att_latency_s=args.att_latency, time_offset_s=args.time_offset), fovs)
    calibs = None
    if "heads" in st:
        _, calibs = stage_heads(args.site, args, fovs)
    if "sequence" in st:
        calibs = calibs or json.load(open(f"{OUT}/{args.site}_heads.json"))["calibs"]
        stage_sequence(args.site, args, fovs, calibs)
    log("DONE")


if __name__ == "__main__":
    main()
