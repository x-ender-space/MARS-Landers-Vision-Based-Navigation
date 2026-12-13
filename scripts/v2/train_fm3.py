#!/usr/bin/env python
"""FM v3 phase 1: build real descent↔map pairs, cache frozen Mars-FM tokens, train the dense matcher,
evaluate on the held-out site (v2 benchmark protocol). DGX only.

  stage pairs : per site, refine true poses, render perturbed references, project GT correspondences
  stage train : train coarse+fine heads on the TRAIN sites (frame-block validation for monitoring)
  stage eval  : MatcherHead("fm3") on the TEST site — noise floor fit on its calibration fold,
                single-frame scoring on both folds (pooled), INS replay; registry records
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from _guard import require_memory  # noqa: E402

require_memory(25)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from run_lvs_benchmark import calib_from_dict  # noqa: E402
from velarya.fm3.model import G, S, DenseMatcherV3, losses  # noqa: E402
from velarya.fm3.pairs import PairSpec, make_pairs  # noqa: E402
from velarya.fm3.train_utils import norm_img  # noqa: E402

ROOT = "/mnt/mars-trn/v2/fm3"
W = 512
SITE_CFG = {
    "lvs": dict(summary="/mnt/mars-trn/v2/results/heads_summary.json"),
    "m2020_rdcam": dict(summary="/mnt/mars-trn/v2/results_sites/m2020_rdcam_heads.json", att_latency=0.057,
                        selection="dense"),
    "msl_mardi": dict(summary="/mnt/mars-trn/v2/results_sites/msl_mardi_heads.json", time_offset=-2.9,
                      selection="all"),
}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def load_site(site, selection=None):
    cfg = SITE_CFG[site]
    if site == "lvs":
        from velarya.bench.m2020 import load_m2020_sequence

        seq = load_m2020_sequence(sclk_fraction="decimal", width=W)
    else:
        from velarya.bench.sites import load_site_sequence

        seq = load_site_sequence(site, width=W, att_latency_s=cfg.get("att_latency", 0.0),
                                 time_offset_s=cfg.get("time_offset", 0.0),
                                 selection=selection or cfg.get("selection", "selected"))
    cal = json.load(open(cfg["summary"]))["calibs"]
    c = calib_from_dict(cal["0"] if "0" in cal else cal[0])
    seq.camera = c.camera(W)
    return seq, c, cal


def stage_pairs(site, n_per_frame, vit):
    out = f"{ROOT}/pairs_{site}"
    os.makedirs(out, exist_ok=True)
    seq, c, _ = load_site(site)
    idx = [i for i, f in enumerate(seq.frames) if 150 < f.agl < 7000]
    log(f"[pairs {site}] {len(seq.frames)} frames, {len(idx)} in 150-7000 m AGL")
    n = 0
    for p in make_pairs(seq, c, idx, PairSpec(n_per_frame=n_per_frame), seed=hash(site) % 1000):
        name = f"{out}/f{p['frame']:04d}_k{p['k']}"
        tl = vit._tokens(p["live"].astype(np.float32)).reshape(G, G, -1).astype(np.float16)
        tr = vit._tokens(p["ref"].astype(np.float32)).reshape(G, G, -1).astype(np.float16)
        np.savez(name, live=p["live"], ref=p["ref"], uv_ref=p["uv_ref"], uv_live=p["uv_live"], tok_l=tl, tok_r=tr,
                 meta=np.array([p["frame"], p["agl"], p["zncc"], p["k"]], np.float64))
        n += 1
        if n % 100 == 0:
            log(f"[pairs {site}] {n} pairs")
    log(f"[pairs {site}] DONE {n} pairs")


class PairSet:
    def __init__(self, files, n_corr=1024, seed=0):
        self.files = files
        self.n = n_corr
        self.rng = np.random.default_rng(seed)

    def batch(self, B, dev):
        sel = self.rng.choice(len(self.files), B, replace=len(self.files) < B)
        tl, tr, il, ir, ul, ur, mk = [], [], [], [], [], [], []
        for k in sel:
            z = np.load(self.files[k])
            m = len(z["uv_ref"])
            pick = self.rng.choice(m, min(self.n, m), replace=False)
            pad = self.n - len(pick)
            u_l = np.concatenate([z["uv_live"][pick], np.zeros((pad, 2), np.float32)])
            u_r = np.concatenate([z["uv_ref"][pick], np.zeros((pad, 2), np.float32)])
            msk = np.r_[np.ones(len(pick)), np.zeros(pad)].astype(np.float32)
            # photometric augmentation of the live image (fine branch only; tokens are cached)
            live = norm_img(z["live"].astype(np.float32))
            live = live * self.rng.uniform(0.8, 1.2) + self.rng.uniform(-0.1, 0.1)
            tl.append(z["tok_l"].astype(np.float32)); tr.append(z["tok_r"].astype(np.float32))
            il.append(live); ir.append(norm_img(z["ref"].astype(np.float32)))
            ul.append(u_l); ur.append(u_r); mk.append(msk)
        T = lambda a: torch.from_numpy(np.stack(a)).to(dev)  # noqa: E731
        return T(tl), T(il)[:, None], T(tr), T(ir)[:, None], T(ul), T(ur), T(mk)


def stage_train(train_sites, steps, tag, dev):
    files = sorted(sum([glob.glob(f"{ROOT}/pairs_{s}/*.npz") for s in train_sites], []))
    frames = sorted({os.path.basename(f).split("_")[0] + os.path.dirname(f) for f in files})
    # frame-block validation split (every 10th block of 5 consecutive frames) — monitoring only
    vset = {fr for n, fr in enumerate(frames) if (n // 5) % 10 == 0}
    va = [f for f in files if os.path.basename(f).split("_")[0] + os.path.dirname(f) in vset]
    tr = [f for f in files if f not in set(va)]
    log(f"[train {tag}] {len(tr)} train pairs, {len(va)} val pairs from {train_sites}")
    model = DenseMatcherV3().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.05)
    dtr, dva = PairSet(tr), PairSet(va, seed=1)
    best = 1e9
    ck = f"{ROOT}/fm3_{tag}.pt"
    for st in range(steps):
        model.train()
        Lc, Lf, info = losses(model, *dtr.batch(4, dev))
        loss = Lc + Lf
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        if st % 250 == 0 or st == steps - 1:
            model.eval()
            with torch.no_grad():
                vs = [losses(model, *dva.batch(4, dev)) for _ in range(4)]
            vl = float(np.mean([a.item() + b.item() for a, b, _ in vs]))
            vacc = float(np.mean([i["coarse_acc"] for *_, i in vs]))
            verr = float(np.mean([i["fine_err_px"] for *_, i in vs]))
            log(f"[train {tag}] step {st:5d} loss {loss.item():.3f} (c {Lc.item():.3f} f {Lf.item():.3f}) "
                f"train acc {info['coarse_acc']:.3f} | val loss {vl:.3f} coarse-acc {vacc:.3f} fine-err {verr:.2f}px")
            if vl < best:
                best = vl
                torch.save({"model": model.state_dict(), "backbone": "rc", "train_sites": train_sites, "step": st,
                            "val_loss": vl, "val_coarse_acc": vacc, "val_fine_err_px": verr}, ck)
    log(f"[train {tag}] saved best {ck} (val {best:.3f})")
    return ck


def stage_eval(test_site, ck, tag):
    from velarya.bench.calibrate import fit_noise_floor
    from velarya.bench.runner import FrameResult, SequenceConfig, run_sequence, run_single_frame, summarize
    from velarya.matching import get_matcher
    from velarya.registry import RunRecord, record_run
    from velarya.runtime.vision import MatcherHead, NoiseFloorHead

    seq, c, cal = load_site(test_site, selection="selected")  # the benchmark frame set of that site
    m = get_matcher("fm3", ckpt=ck)
    head = MatcherHead(seq.terrain, seq.camera, m)
    rows = []
    floors = {}
    for fold in (0, 1):
        cal_idx, test_idx = seq.split(fold)
        sm, sp, _ = fit_noise_floor(seq, cal_idx, c, head, prior_sigma_h=150.0)
        floors[fold] = (sm, sp)
        rs = run_single_frame(seq, NoiseFloorHead(head, sm, sp, seq.camera.fx), test_idx, c, prior_sigma_h=150.0, seeds=2)
        rows += rs
        mm = summarize(rs)
        log(f"[eval {tag} on {test_site} fold {fold}] fix {mm['fix_rate']:.2f} med {mm.get('median_m', np.nan):.1f} "
            f"<25 {mm.get('frac_lt25', np.nan):.2f} cw {mm['confident_wrong_rate']:.2f}")
    mm = summarize(rows)
    log(f"[eval {tag} on {test_site} POOLED] n {mm['n_trials']} fix {mm['fix_rate']:.2f} med {mm.get('median_m', np.nan):.1f} "
        f"p90 {mm.get('p90_m', np.nan):.1f} <10 {mm.get('frac_lt10', np.nan):.2f} <25 {mm.get('frac_lt25', np.nan):.2f} "
        f"cw {mm['confident_wrong_rate']:.2f} NEESmed {mm['nees_h_median']:.2f} | by-alt "
        + " ".join(f"{k}:{v.get('median_m', float('nan')):.0f}" for k, v in mm["by_altitude"].items()))
    record_run(RunRecord(f"fm3/{tag}/{test_site}/single_frame", mm, config={"ckpt": ck, "floors": floors}))
    hs = NoiseFloorHead(head, *floors[0], seq.camera.fx)
    seqs = [run_sequence(seq, hs, c, SequenceConfig(seed=s, map_tie_sigma_m=10.0)) for s in range(3)]
    agg = {k: float(np.median([r[k] for r in seqs])) for k in seqs[0] if k != "track"}
    log(f"[eval {tag} on {test_site} INS] terminal med {agg['terminal_median_m']:.1f} m final {agg['final_err_h_m']:.1f} m "
        f"NEES {agg['terminal_nees_h_mean']:.1f} vision {agg['vision_accepted']:.0f}/{agg['vision_attempts']:.0f}")
    record_run(RunRecord(f"fm3/{tag}/{test_site}/sequence", agg, config={"ckpt": ck}))
    json.dump({"single": mm, "sequence": agg, "rows": [r.__dict__ for r in rows]},
              open(f"{ROOT}/eval_{tag}_{test_site}.json", "w"), default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="pairs,train,eval")
    ap.add_argument("--pair-sites", default="lvs,m2020_rdcam,msl_mardi")
    ap.add_argument("--train", default="lvs,m2020_rdcam")
    ap.add_argument("--test", default="msl_mardi")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--n-per-frame", type=int, default=4)
    ap.add_argument("--tag", default="jz2gale")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st = args.stage.split(",")
    if "pairs" in st:
        from velarya.fm.dense import FrozenViT

        vit = FrozenViT.load("rc", dev)
        for s in args.pair_sites.split(","):
            if not glob.glob(f"{ROOT}/pairs_{s}/*.npz"):
                stage_pairs(s, args.n_per_frame, vit)
        del vit
        torch.cuda.empty_cache()
    ck = f"{ROOT}/fm3_{args.tag}.pt"
    if "train" in st:
        ck = stage_train(args.train.split(","), args.steps, args.tag, dev)
    if "eval" in st:
        stage_eval(args.test, ck, args.tag)
    log("DONE")


if __name__ == "__main__":
    main()
