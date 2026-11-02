#!/usr/bin/env python
"""v2 real-frame metric benchmark on the Mars 2020 LVS descent (DGX).

Stages (``--stage``, comma-separated; default all):
  timing   SCLK-fraction A/B (v1 'ticks' vs correct 'decimal'): which makes real frames agree with renders
  heads    2-fold CV: calibrate camera on one fold, score every vision head on the other (single-frame,
           dispersed 150 m prior). Heads: v1 nadir translation (±CLAY lock), v3 pose-align (lcn/grad),
           matchers (zncc/sift/loftr/lightglue/roma where installed)
  sequence INS replay through TRNNavigator with the best head vs v1 vs no vision
  fm       P5 ablation: wide prior (600 m) — no search vs appearance search vs Mars-FM-embedding search
  mc       Monte-Carlo landing statistics: v1 Gaussian vision vs the empirical model from the best head
Every stage writes a RunRecord to the registry and its per-frame rows to OUT.
"""
import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(__file__))
from _guard import require_memory  # noqa: E402

require_memory(20)

import numpy as np  # noqa: E402

from velarya.bench.calibrate import CameraCalibration, calibrate_camera, estimate_mount, fit_noise_floor  # noqa: E402
from velarya.bench.m2020 import load_m2020_sequence  # noqa: E402
from velarya.bench.runner import SequenceConfig, run_sequence, run_single_frame, summarize  # noqa: E402
from velarya.matching import available_matchers, get_matcher  # noqa: E402
from velarya.registry import RunRecord, record_run  # noqa: E402
from velarya.runtime.vision import (  # noqa: E402
    CandidateSearch, MatcherHead, NadirTranslationHead, NoiseFloorHead, PoseAlignHead,
)

OUT = "/mnt/mars-trn/v2/results"
os.makedirs(OUT, exist_ok=True)
W_CAL, W = 256, 512


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def save(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def calib_from_dict(d):
    from velarya.geometry.camera import PinholeCamera
    from velarya.geometry.se3 import exp_so3

    if d.get("fixed"):
        fx, fy, cx, cy, w, h = d["fixed"]
        return CameraCalibration(d["fov_deg"], d["rot90"], d["flip"], exp_so3(np.radians(d["mount_rotvec_deg"])),
                                 d["score"], aspect=d.get("aspect", 1.0), fixed=PinholeCamera(fx, fy, cx, cy, int(w), int(h)))

    return CameraCalibration(d["fov_deg"], d["rot90"], d["flip"], exp_so3(np.radians(d["mount_rotvec_deg"])), d["score"],
                             aspect=d.get("aspect", 1.0))


def calibrate(seq, idx):
    seq.camera = seq.camera.__class__.from_fov(90, W_CAL)
    c = calibrate_camera(seq, idx, width=W_CAL, fov_grid=(70, 75, 80, 85, 90, 95), max_frames=14)
    seq.camera = c.camera(W)
    # refine the mounting at full benchmark resolution (1 px at 256 ≈ 0.34°)
    sel = [i for i in idx if 150 < seq.frames[i].agl < 7000]
    R_m, z, n = estimate_mount(seq, sel, seq.camera, c.rot90, c.flip, c.R_mount, iters=2)
    c.R_mount = R_m
    c.log.append({"stage": "mount_fullres", "n": n, "zncc": z})
    return c


def mount_zncc(c):
    m = [e for e in c.log if e.get("stage") == "mount"]
    return m[-1]["zncc"] if m else float("nan")


def cadence_irregularity(seq):
    """Mean |change of successive frame intervals| (s). LVS shoots at a steady cadence (~3.37 s early):
    the correct SCLK reading gives ≈constant intervals (3.4, 3.3, 3.4 …); the wrong 'ticks' reading
    drops the fraction and yields integer-second jitter (3, 3, 4, 3, 3, 4 …). The mean (not the median)
    is required — the median of that 3/3/4 pattern is ~0 and picks the wrong answer."""
    t = np.sort([f.meta["et"] for f in seq.frames])
    d = np.diff(t)
    return float(np.mean(np.abs(np.diff(d))))


def stage_timing(args):
    res = {}
    for mode in ("decimal", "ticks"):
        seq = load_m2020_sequence(sclk_fraction=mode, width=W_CAL)
        cal, _ = seq.split(0)
        c = calibrate(seq, cal)
        res[mode] = {"calib": c.to_dict(), "mount_zncc": mount_zncc(c), "n_frames": len(seq.frames),
                     "cadence_irregularity_s": cadence_irregularity(seq)}
        log(f"[timing] {mode}: score {c.score:.3f} mount-zncc {mount_zncc(c):.3f} fov {c.fov_deg} "
            f"rot90 {c.rot90} flip {c.flip} mount {np.round(c.to_dict()['mount_rotvec_deg'], 2)}")
    best = min(("decimal", "ticks"), key=lambda m: res[m]["cadence_irregularity_s"])
    res["chosen"] = best
    log(f"[timing] cadence irregularity decimal {res['decimal']['cadence_irregularity_s']:.3f}s "
        f"ticks {res['ticks']['cadence_irregularity_s']:.3f}s -> {best}")
    save("timing_ab.json", res)
    record_run(RunRecord("lvs/timing_ab", {f"{m}_{k}": res[m][k] for m in ("decimal", "ticks")
                                           for k in ("mount_zncc", "cadence_irregularity_s")} | {"chosen": best},
                         notes="LVS frames are shot at a steady cadence: the correct SCLK reading has regular intervals. "
                               "Rotation-only ZNCC cannot discriminate (rotation absorbs sub-second position offsets)."))
    return best


def build_heads(seq, which, fm_clay=None):
    T, cam = seq.terrain, seq.camera
    heads = {}
    if "nadir_v1" in which:
        heads["nadir_v1"] = NadirTranslationHead(T, cam)
    if "nadir_v1_clay" in which and fm_clay is not None:
        heads["nadir_v1_clay"] = NadirTranslationHead(T, cam, feature_fn=fm_clay.dense, feat_stride_px=cam.width / 37.0,
                                                      name="nadir_translation_v1_clay")
    if "pose_lcn" in which:
        heads["pose_lcn"] = PoseAlignHead(T, cam, features="lcn", name="pose_align_lcn")
    if "pose_grad" in which:
        heads["pose_grad"] = PoseAlignHead(T, cam, features="grad", name="pose_align_grad")
    avail = available_matchers()
    for m in ("zncc", "sift", "loftr", "lightglue", "roma"):
        if f"match_{m}" in which and avail.get(m):
            try:
                heads[f"match_{m}"] = MatcherHead(T, cam, get_matcher(m))
            except Exception as e:  # noqa: BLE001
                log(f"matcher {m} unavailable: {e!r}")
    return heads


def stage_heads(args, mode):
    which = args.heads.split(",")
    fm_clay = None
    if "nadir_v1_clay" in which:
        try:
            from velarya.fm.dense import FrozenViT

            fm_clay = FrozenViT.load("clay")
        except Exception as e:  # noqa: BLE001
            log(f"CLAY unavailable: {e!r}")
    all_rows = {}
    calibs = {}
    for fold in (0, 1):
        seq = load_m2020_sequence(sclk_fraction=mode, width=W)
        cal, test = seq.split(fold)
        c = calibrate(seq, cal)
        calibs[fold] = c.to_dict()
        calibs[f"floors_{fold}"] = {}
        log(f"[fold {fold}] calib {c.to_dict()}  test frames {len(test)}")
        floors = {}
        for name, head in build_heads(seq, which, fm_clay).items():
            t = time.time()
            if name != "nadir_v1":  # nadir_v1 stays exactly as v1 shipped it (the faithful baseline)
                sm, sp, _ = fit_noise_floor(seq, cal, c, head, prior_sigma_h=args.prior)
                floors[name] = (sm, sp)
                head = NoiseFloorHead(head, sm, sp, seq.camera.fx)
            rows = run_single_frame(seq, head, test, c, prior_sigma_h=args.prior, seeds=args.seeds)
            all_rows.setdefault(name, []).extend([r.__dict__ for r in rows])
            calibs[f"floors_{fold}"][name] = floors.get(name)
            m = summarize(rows)
            log(f"[fold {fold}] {name:16s} fix {m['fix_rate']:.2f} med {m.get('median_m', float('nan')):8.1f} "
                f"p90 {m.get('p90_m', float('nan')):8.1f} <25m {m.get('frac_lt25', float('nan')):.2f} "
                f"cw {m['confident_wrong_rate']:.2f} NEES {m['nees_h_mean']:.1f}  ({time.time()-t:.0f}s)")
    # merge with an earlier run (lets a subset of heads be re-run without redoing the others)
    prev_rows = os.path.join(OUT, "heads_rows.json")
    if args.merge and os.path.exists(prev_rows):
        old = json.load(open(prev_rows))
        old_cal = json.load(open(os.path.join(OUT, "heads_summary.json"))).get("calibs", {})
        for k, v in old.items():
            all_rows.setdefault(k, v)
        for k, v in old_cal.items():
            if k.startswith("floors_") and isinstance(v, dict):
                calibs.setdefault(k, {})
                for hk, hv in v.items():
                    calibs[k].setdefault(hk, hv)
    summary = {}
    from velarya.bench.runner import FrameResult

    for name, rows in all_rows.items():
        m = summarize([FrameResult(**r) for r in rows])
        summary[name] = m
        record_run(RunRecord(f"lvs/heads/{name}", m, config={"prior_sigma_h": args.prior, "seeds": args.seeds,
                                                              "sclk": mode, "width": W, "calibs": calibs},
                             notes="real M2020 LVS frames vs SPICE truth, 2-fold CV camera self-calibration"))
    save("heads_rows.json", all_rows)
    save("heads_summary.json", {"summary": summary, "calibs": calibs, "sclk": mode})
    return summary, calibs


def with_floor(name, head, floors, fx):
    f = (floors or {}).get(name)
    return NoiseFloorHead(head, f[0], f[1], fx) if (f and head is not None) else head


def stage_sequence(args, mode, best_head, calib, floors=None):
    seq = load_m2020_sequence(sclk_fraction=mode, width=W)
    c = calib_from_dict(calib)
    seq.camera = c.camera(W)
    out = {}
    heads = {k: with_floor(k, h, floors, seq.camera.fx) for k, h in build_heads(seq, [best_head, "nadir_v1"]).items()}
    heads["none"] = None
    for name, head in heads.items():
        rs = []
        for s in range(args.seq_seeds):
            r = run_sequence(seq, head, c, SequenceConfig(seed=s, map_tie_sigma_m=args.map_tie))
            rs.append({k: v for k, v in r.items() if k != "track"})
            if s == 0:
                save(f"sequence_track_{name}.json", r["track"])
        agg = {k: float(np.median([r[k] for r in rs])) for k in rs[0]}
        out[name] = agg
        log(f"[sequence] {name:16s} terminal med {agg['terminal_median_m']:.1f} m  final {agg['final_err_h_m']:.1f} m "
            f"(σ {agg['final_sigma_h_m']:.1f}, NEES {agg['terminal_nees_h_mean']:.1f})  vision {agg['vision_accepted']:.0f}/{agg['vision_attempts']:.0f}")
        record_run(RunRecord(f"lvs/sequence/{name}", agg, config={"seeds": args.seq_seeds, "calib": calib, "sclk": mode},
                             notes="INS replay of SPICE truth (IMU+TDS velocity+altimeter modelled) + real LVS frames"))
    save("sequence_summary.json", out)
    return out


def stage_fm(args, mode, calib, floors=None):
    from velarya.fm.dense import FrozenViT

    seq = load_m2020_sequence(sclk_fraction=mode, width=W)
    c = calib_from_dict(calib)
    seq.camera = c.camera(W)
    T, cam = seq.terrain, seq.camera
    rc = FrozenViT.load("rc")
    variants = {
        "no_search": PoseAlignHead(T, cam, name="pose_nosearch"),
        "search_zncc": PoseAlignHead(T, cam, search=CandidateSearch(T, cam), name="pose_search_zncc"),
        "search_fm_rc": PoseAlignHead(T, cam, search=CandidateSearch(T, cam, embed_fn=rc.embed), name="pose_search_fm"),
    }
    idx = list(range(len(seq.frames)))
    fl = (floors or {}).get("pose_lcn")
    out = {}
    for name, head in variants.items():
        if fl:
            head = NoiseFloorHead(head, fl[0], fl[1], cam.fx)
        t = time.time()
        rows = run_single_frame(seq, head, idx, c, prior_sigma_h=args.wide_prior, seeds=1)
        m = summarize(rows)
        out[name] = m
        log(f"[fm] {name:14s} fix {m['fix_rate']:.2f} med {m.get('median_m', float('nan')):8.1f} "
            f"<50m {m.get('frac_lt50', float('nan')):.2f} cw {m['confident_wrong_rate']:.2f} ({time.time()-t:.0f}s)")
        record_run(RunRecord(f"lvs/fm_ablation/{name}", m, config={"prior_sigma_h": args.wide_prior, "calib": calib}))
    save("fm_ablation.json", out)
    return out


def stage_mc(args, best_head):
    from velarya.montecarlo import EmpiricalVision, GaussianVision, campaign_stats, run_campaign

    rows = json.load(open(os.path.join(OUT, "heads_rows.json")))
    models = {"gaussian_v1": GaussianVision(), f"empirical_{best_head}": EmpiricalVision.from_rows(rows[best_head])}
    tied = EmpiricalVision.from_rows(rows[best_head], name="tied")
    tied.map_tie_sigma_m = args.map_tie / np.sqrt(2)  # per-axis share of the ~map-tie horizontal error
    models[f"empirical_{best_head}_maptie"] = tied
    if "nadir_v1" in rows:
        models["empirical_nadir_v1"] = EmpiricalVision.from_rows(rows["nadir_v1"])
    out = {}
    for name, model in models.items():
        st = campaign_stats(run_campaign(args.mc_n, model))
        out[name] = st
        log(f"[mc] {name:24s} success {st['success_rate']:.3f} miss P50 {st['miss_p50']:.1f} P99 {st['miss_p99']:.1f} "
            f"NEES {st['nees_h_mean']:.1f}")
        record_run(RunRecord(f"mc/{name}", st, config={"n": args.mc_n}))
    save("mc_summary.json", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="timing,heads,sequence,fm,mc")
    ap.add_argument("--heads", default="nadir_v1,nadir_v1_clay,pose_lcn,pose_grad,match_zncc,match_sift,match_loftr,"
                                       "match_lightglue,match_roma")
    ap.add_argument("--prior", type=float, default=150.0)
    ap.add_argument("--wide-prior", type=float, default=600.0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seq-seeds", type=int, default=5)
    ap.add_argument("--mc-n", type=int, default=1000)
    ap.add_argument("--sclk", default=None)
    ap.add_argument("--map-tie", type=float, default=10.0, help="navigator map-tie σ floor (m), from the cal-fold start-at-truth floor")
    ap.add_argument("--merge", action="store_true", help="merge heads into existing heads_rows.json")
    args = ap.parse_args()
    stages = args.stage.split(",")
    mode = args.sclk
    if "timing" in stages:
        mode = stage_timing(args)
    mode = mode or "decimal"
    summary = calibs = None
    if "heads" in stages:
        summary, calibs = stage_heads(args, mode)
    else:
        s = json.load(open(os.path.join(OUT, "heads_summary.json")))
        summary, calibs = s["summary"], s["calibs"]
    cands = {k: v for k, v in summary.items() if not k.startswith("nadir") and v.get("n_fix", 0) > 0}
    best = min(cands, key=lambda k: (summary[k].get("median_m", 1e9) * (1 + summary[k]["confident_wrong_rate"])
                                     / max(summary[k]["fix_rate"], 1e-3))) if cands else "pose_lcn"
    log(f"best head: {best}")
    calib = calibs.get(0, calibs.get("0"))
    floors = calibs.get("floors_0")
    for st, fn in (("sequence", lambda: stage_sequence(args, mode, best, calib, floors)),
                   ("fm", lambda: stage_fm(args, mode, calib, floors)),
                   ("mc", lambda: stage_mc(args, best))):
        if st in stages:
            try:
                fn()
            except Exception:  # noqa: BLE001
                log(f"stage {st} failed:\n{traceback.format_exc()}")
    log("DONE")


if __name__ == "__main__":
    main()
