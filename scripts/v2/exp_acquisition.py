#!/usr/bin/env python
"""Experiment B — km-scale uncertainty: correlation vs FM-embedding retrieval vs hybrid (real LVS frames).

Every method sees the same rectified frame and the same prior window (prior ± 3σ); each coarse estimate
is refined by the same v3 pose-align head. Reports coarse/final accuracy per σ plus onboard compute and
storage per method (correlation map vs embedding DB fp16 vs PCA-128 int8).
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
from velarya.bench.acquisition import build_tile_db, correlate_window, map_at_gsd, rectify_to_ground  # noqa: E402
from velarya.bench.m2020 import load_m2020_sequence  # noqa: E402
from velarya.flight.compute_budget import vit_l14_518  # noqa: E402
from velarya.registry import RunRecord, record_run  # noqa: E402
from velarya.runtime.vision import NoiseFloorHead, PoseAlignHead  # noqa: E402

BANDS = [(1000, 1800), (1800, 3000), (3000, 4500), (4500, 7000)]
N_PX = 128


def band_of(agl):
    for b in BANDS:
        if b[0] <= agl < b[1]:
            return b
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigmas", default="1000,3000,8000")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--models", default="rc,clay")
    ap.add_argument("--adapter", default=None, help="fine-tuned retrieval head for RC (adds model 'rcft')")
    ap.add_argument("--tag", default="")
    ap.add_argument("--bands", default=None, help="altitude bands as lo-hi,lo-hi (m AGL); default BANDS")
    args = ap.parse_args()
    global BANDS
    if args.bands:
        BANDS = [tuple(int(x) for x in b.split("-")) for b in args.bands.split(",")]
    from velarya.fm.dense import FrozenViT

    summ = json.load(open(os.path.join(OUT, "heads_summary.json")))
    calibs = {f: calib_from_dict(summ["calibs"][str(f)]) for f in (0, 1)}
    floor = summ["calibs"]["floors_0"].get("pose_lcn") or (10.0, 1.0)
    seq = load_m2020_sequence(sclk_fraction="decimal", width=W)
    fov = calibs[0].fov_deg
    seq.camera = calibs[0].camera(W)
    vits = {m: FrozenViT.load(m) for m in args.models.split(",")}
    embed = {m: v.embed for m, v in vits.items()}
    if args.adapter:
        from velarya.fm.adapter import load_retrieval_head

        head_ft = load_retrieval_head(args.adapter, vits["rc"].device)
        embed["rcft"] = lambda im: head_ft(vits["rc"]._tokens(im))
    # ---- onboard products per band (built "on the ground") ----
    prod = {}
    for b in BANDS:
        half = 0.5 * b[0] * np.tan(np.radians(fov / 2))
        gsd = 2 * half / N_PX
        omap = map_at_gsd(seq.terrain, gsd)
        dbs = {}
        for m, fn in embed.items():
            db = build_tile_db(omap, fn, half, N_PX, stride_m=half / 2)
            db.compress(128)
            dbs[m] = db
            log(f"[db] band {b} model {m}: {len(db.centers)} tiles, fp16 {db.bytes_fp16()/1e6:.2f} MB, "
                f"int8-128 {db.bytes_q()/1e6:.2f} MB, built {db.build_s:.0f}s")
        map_bytes = int(np.isfinite(omap.ortho).sum())  # uint8 onboard map
        prod[b] = {"half": half, "gsd": omap.gsd, "omap": omap, "dbs": dbs, "map_bytes": map_bytes}
        log(f"[map] band {b}: gsd {omap.gsd:.1f} m, onboard map {map_bytes/1e6:.2f} MB")
    frames = [i for i, f in enumerate(seq.frames) if band_of(f.agl)]
    sigmas = [float(s) for s in args.sigmas.split(",")]
    methods = ["corr"] + [f"retr_{m}" for m in embed] + [f"retr_{m}_q" for m in embed] + [f"hyb_{m}" for m in embed]
    rows = []
    for i in frames:
        f = seq.frames[i]
        fold = 0 if i % 2 == 0 else 1  # frame i is in the TEST half of fold (i % 2) -> use that fold's calibration
        c = calibs[fold]
        R = c.attitude(f.R_wc_nav)
        live = c.image(f.image, seq.camera)
        b = band_of(f.agl)
        P = prod[b]
        agl_meas = f.agl * (1 + np.random.default_rng(i).normal(0, 0.01))
        rect, rmask = rectify_to_ground(live, seq.camera, R, agl_meas, P["half"], N_PX)  # retrieval input (128 px)
        if rmask.mean() < 0.8:
            continue
        # correlation template must match the onboard map's exact scale (else a band-dependent scale error)
        n_c = int(round(2 * P["half"] / P["gsd"]))
        rect_c, rmask_c = rectify_to_ground(live, seq.camera, R, agl_meas, P["half"], n_c)
        e_live = {m: fn(np.where(rmask, rect, np.nanmean(rect))) for m, fn in embed.items()}
        head = NoiseFloorHead(PoseAlignHead(seq.terrain, seq.camera, name="refine"), floor[0], floor[1], seq.camera.fx)
        for sg in sigmas:
            for s in range(args.seeds):
                rng = np.random.default_rng(10000 * i + 100 * int(sg) + s)
                prior = f.C_true[:2] + rng.normal(0, sg, 2)
                win = (prior[0] - 3 * sg, prior[0] + 3 * sg, prior[1] - 3 * sg, prior[1] + 3 * sg)
                est = {}
                t = time.time()
                cr = correlate_window(P["omap"], rect_c, rmask_c, win)
                est["corr"] = (cr.xy if cr else None, 3 * P["gsd"], time.time() - t, cr.flops if cr else np.nan)
                for m in embed:
                    db = P["dbs"][m]
                    for q in (False, True):
                        t = time.time()
                        hits = db.query(e_live[m], win, compressed=q, k=3)
                        nwin = len(hits)
                        est[f"retr_{m}{'_q' if q else ''}"] = (hits[0][0] if hits else None, db.stride_m / 2,
                                                              time.time() - t, vit_l14_518())
                        if not q:  # hybrid: local correlation around the top-3 retrievals
                            t = time.time()
                            best = None
                            for cxy, _ in hits:
                                r2 = db.stride_m
                                cw = correlate_window(P["omap"], rect_c, rmask_c, (cxy[0] - r2, cxy[0] + r2, cxy[1] - r2, cxy[1] + r2))
                                if cw and (best is None or cw.peak > best.peak):
                                    best = cw
                            est[f"hyb_{m}"] = (best.xy if best else None, 3 * P["gsd"], time.time() - t,
                                               vit_l14_518() + (best.flops * 3 if best else 0))
                    del nwin
                for meth in methods:
                    xy, r_ref, dt, fl = est.get(meth, (None, 0, 0, np.nan))
                    row = {"frame": i, "agl": f.agl, "sigma": sg, "seed": s, "method": meth, "coarse_err": np.nan,
                           "final_err": np.nan, "fix": False, "t_s": dt, "flops": fl, "half": P["half"]}
                    if xy is not None:
                        row["coarse_err"] = float(np.linalg.norm(xy - f.C_true[:2]))
                        C0 = np.array([xy[0], xy[1], f.C_true[2] + rng.normal(0, 10)])
                        rr = max(r_ref, 30.0)
                        fx = head(live, R, C0, np.diag([rr**2, rr**2, 100.0]))
                        if fx is not None:
                            row["fix"] = True
                            row["final_err"] = float(np.linalg.norm(fx.C[:2] - f.C_true[:2]))
                            row["final_sigma"] = float(np.sqrt(np.max(np.linalg.eigvalsh(fx.cov[:2, :2]))))
                    rows.append(row)
        log(f"frame {i} agl {f.agl:5.0f} done " + " ".join(
            f"{r['method']}:{r['coarse_err']:.0f}/{r['final_err']:.0f}" for r in rows[-len(methods):]))
    # ---- summary ----
    out = {"products": {f"{b[0]}-{b[1]}": {"gsd": prod[b]["gsd"], "map_MB": prod[b]["map_bytes"] / 1e6,
                                           **{f"db_{m}_fp16_MB": prod[b]["dbs"][m].bytes_fp16() / 1e6 for m in embed},
                                           **{f"db_{m}_int8_MB": prod[b]["dbs"][m].bytes_q() / 1e6 for m in embed},
                                           **{f"db_{m}_tiles": len(prod[b]["dbs"][m].centers) for m in embed}}
                        for b in BANDS}, "results": {}}
    for sg in sigmas:
        for meth in methods:
            R_ = [r for r in rows if r["sigma"] == sg and r["method"] == meth]
            if not R_:
                continue
            ce = np.array([r["coarse_err"] for r in R_])
            fe = np.array([r["final_err"] for r in R_])
            fs = np.array([r.get("final_sigma", np.nan) for r in R_])
            ok = np.isfinite(fe)
            cw = ok & (fe > 50) & (fe > 3 * np.nan_to_num(fs, nan=1e9))
            m = {"n": len(R_), "coarse_median_m": float(np.nanmedian(ce)),
                 "coarse_within_half_footprint": float(np.nanmean(ce < np.array([r["half"] / 2 for r in R_]))),
                 "final_median_m": float(np.nanmedian(fe)) if ok.any() else np.nan,
                 "final_lt50": float(np.mean(np.nan_to_num(fe, nan=1e9) < 50)),
                 "fix_rate": float(ok.mean()), "confident_wrong": float(cw.mean()),
                 "gflop_per_query": float(np.nanmedian([r["flops"] for r in R_]) / 1e9),
                 "time_s_median": float(np.median([r["t_s"] for r in R_]))}
            out["results"][f"{meth}@{int(sg)}"] = m
            log(f"[acq σ={int(sg):5d}] {meth:13s} coarse med {m['coarse_median_m']:7.0f} m  final med "
                f"{m['final_median_m']:7.1f} m  <50m {m['final_lt50']:.2f}  cw {m['confident_wrong']:.2f}  "
                f"{m['gflop_per_query']:8.2f} GFLOP")
            record_run(RunRecord(f"lvs/acquisition{args.tag}/{meth}@{int(sg)}", m,
                                 config={"bands": BANDS, "n_px": N_PX, "seeds": args.seeds}))
    save(f"acquisition{args.tag}_rows.json", rows)
    save(f"acquisition{args.tag}_summary.json", out)
    log(json.dumps(out["products"], indent=1))
    log("DONE")


if __name__ == "__main__":
    main()
