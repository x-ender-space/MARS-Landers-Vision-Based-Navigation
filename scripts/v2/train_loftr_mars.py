#!/usr/bin/env python
"""FM v3 phase 2a: fine-tune LoFTR's coarse matching transformer on REAL descent↔map pairs.

Pretrained LoFTR (outdoor) is the initialisation; only `loftr_coarse` is trained (backbone + fine stage
frozen so sub-pixel refinement stays consistent). Loss: negative log of the dual-softmax confidence at the
ground-truth coarse correspondences (cell = round(uv / 8) on the 1/8 grid). Same real pairs and site
hold-out as train_fm3.py; evaluation reuses its stage_eval through the LoFTR adapter."""
import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from _guard import require_memory  # noqa: E402

require_memory(25)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = "/mnt/mars-trn/v2/fm3"
S, STRIDE = 512, 8
G = S // STRIDE


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def unit(a):
    a = np.nan_to_num(np.asarray(a, np.float32))
    v = a[a > 0] if (a > 0).mean() > 0.2 else a
    lo, hi = np.percentile(v, [1, 99])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


class Pairs:
    def __init__(self, files, n=512, seed=0):
        self.files, self.n, self.rng = files, n, np.random.default_rng(seed)

    def batch(self, B, dev):
        I0, I1, C0, C1, M = [], [], [], [], []
        for k in self.rng.choice(len(self.files), B, replace=len(self.files) < B):
            z = np.load(self.files[k])
            m = len(z["uv_ref"])
            pick = self.rng.choice(m, min(self.n, m), replace=False)
            ul, ur = z["uv_live"][pick], z["uv_ref"][pick]
            cl = np.clip(np.round(ul / STRIDE).astype(int), 0, G - 1)
            cr = np.clip(np.round(ur / STRIDE).astype(int), 0, G - 1)
            pad = self.n - len(pick)
            C0.append(np.r_[cl[:, 1] * G + cl[:, 0], np.zeros(pad, int)])
            C1.append(np.r_[cr[:, 1] * G + cr[:, 0], np.zeros(pad, int)])
            M.append(np.r_[np.ones(len(pick)), np.zeros(pad)])
            live = unit(z["live"]) * self.rng.uniform(0.85, 1.15)
            I0.append(np.clip(live, 0, 1))
            I1.append(unit(z["ref"]))
        T = lambda a, dt=torch.float32: torch.as_tensor(np.stack(a), dtype=dt, device=dev)  # noqa: E731
        return T(I0)[:, None], T(I1)[:, None], T(C0, torch.long), T(C1, torch.long), T(M)


def coarse_loss(net, i0, i1, c0, c1, m):
    f0, f1 = net._pair_features({"image0": i0, "image1": i1})
    a, b = f0["coarse"], f1["coarse"]
    n, c, h, w = a.shape
    a = a.permute(0, 2, 3, 1).reshape(n, -1, c).contiguous()
    b = b.permute(0, 2, 3, 1).reshape(n, -1, c).contiguous()
    a, b = net.loftr_coarse(a, b, None, None)
    sim = torch.einsum("nlc,nsc->nls", a, b) / c / net.coarse_matching.temperature
    logp = F.log_softmax(sim, 1) + F.log_softmax(sim, 2)
    lp = torch.gather(logp.flatten(1), 1, c0 * (h * w) + c1)
    loss = -(lp * m).sum() / m.sum()
    with torch.no_grad():
        acc = ((sim.argmax(2).gather(1, c0) == c1).float() * m).sum() / m.sum()
    return loss, acc.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="lvs,m2020_rdcam")
    ap.add_argument("--test", default="msl_mardi")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--tag", default="loftr_jz2gale")
    ap.add_argument("--stage", default="train,eval")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = f"{ROOT}/{args.tag}.pt"
    if "train" in args.stage:
        import kornia.feature as KF

        net = KF.LoFTR(pretrained="outdoor").to(dev)
        for p in net.parameters():
            p.requires_grad = False
        for p in net.loftr_coarse.parameters():
            p.requires_grad = True
        files = sorted(sum([glob.glob(f"{ROOT}/pairs_{s}/*.npz") for s in args.train.split(",")], []))
        key = lambda f: os.path.basename(f).split("_")[0] + os.path.dirname(f)  # noqa: E731
        frames = sorted({key(f) for f in files})
        vset = {fr for n, fr in enumerate(frames) if (n // 5) % 10 == 0}
        va = [f for f in files if key(f) in vset]
        tr = [f for f in files if key(f) not in vset]
        log(f"[{args.tag}] {len(tr)} train / {len(va)} val pairs from {args.train}")
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
        dtr, dva = Pairs(tr), Pairs(va, seed=1)
        best = 1e9
        for st in range(args.steps):
            net.train()
            loss, acc = coarse_loss(net, *dtr.batch(2, dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.loftr_coarse.parameters(), 1.0)
            opt.step()
            if st % 250 == 0 or st == args.steps - 1:
                net.eval()
                with torch.no_grad():
                    vs = [coarse_loss(net, *dva.batch(2, dev)) for _ in range(6)]
                vl = float(np.mean([v[0].item() for v in vs]))
                vacc = float(np.mean([v[1] for v in vs]))
                log(f"[{args.tag}] step {st:5d} loss {loss.item():.3f} acc {acc:.3f} | val loss {vl:.3f} coarse-acc {vacc:.3f}")
                if vl < best:
                    best = vl
                    torch.save({"model": net.state_dict(), "step": st, "val_loss": vl, "val_acc": vacc,
                                "train_sites": args.train}, ck)
        log(f"[{args.tag}] saved best {ck} (val {best:.3f})")
    if "eval" in args.stage:
        from train_fm3 import load_site
        from velarya.bench.calibrate import fit_noise_floor
        from velarya.bench.runner import SequenceConfig, run_sequence, run_single_frame, summarize
        from velarya.matching.adapters import LoFTRMatcher
        from velarya.registry import RunRecord, record_run
        from velarya.runtime.vision import MatcherHead, NoiseFloorHead

        seq, c, _ = load_site(args.test, selection="selected")
        head = MatcherHead(seq.terrain, seq.camera, LoFTRMatcher(ckpt=ck))
        rows, floors = [], {}
        for fold in (0, 1):
            cal, test = seq.split(fold)
            sm, sp, _ = fit_noise_floor(seq, cal, c, head, prior_sigma_h=150.0)
            floors[fold] = (sm, sp)
            rows += run_single_frame(seq, NoiseFloorHead(head, sm, sp, seq.camera.fx), test, c, prior_sigma_h=150.0, seeds=2)
        mm = summarize(rows)
        log(f"[eval {args.tag} on {args.test} POOLED] n {mm['n_trials']} fix {mm['fix_rate']:.2f} med {mm.get('median_m', np.nan):.1f} "
            f"<10 {mm.get('frac_lt10', np.nan):.2f} <25 {mm.get('frac_lt25', np.nan):.2f} cw {mm['confident_wrong_rate']:.2f} "
            f"NEESmed {mm['nees_h_median']:.2f} | by-alt " + " ".join(f"{k}:{v.get('median_m', float('nan')):.0f}" for k, v in mm["by_altitude"].items()))
        record_run(RunRecord(f"fm3/{args.tag}/{args.test}/single_frame", mm, config={"ckpt": ck, "floors": floors}))
        hs = NoiseFloorHead(head, *floors[0], seq.camera.fx)
        seqs = [run_sequence(seq, hs, c, SequenceConfig(seed=s, map_tie_sigma_m=10.0)) for s in range(3)]
        agg = {k: float(np.median([r[k] for r in seqs])) for k in seqs[0] if k != "track"}
        log(f"[eval {args.tag} on {args.test} INS] terminal med {agg['terminal_median_m']:.1f} m final {agg['final_err_h_m']:.1f} m "
            f"NEES {agg['terminal_nees_h_mean']:.1f} vision {agg['vision_accepted']:.0f}/{agg['vision_attempts']:.0f}")
        record_run(RunRecord(f"fm3/{args.tag}/{args.test}/sequence", agg, config={"ckpt": ck}))
    log("DONE")


if __name__ == "__main__":
    main()
