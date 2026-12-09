#!/usr/bin/env python
"""Navigation demo — the navigator correcting itself with real descent images (DGX).

Unlike v1's navigation_demo.mp4 (vision fixes = truth + 2 m Gaussian, plus ESA MARCONI ranging), every
vision fix here comes from a real descent frame processed by the v2 head, gated by the χ² test, and fused
into the error-state INS. Truth = SPICE. Panels:
  real frame | map rendered at the navigator's estimate | wide map (truth / estimate / fixes)
  zoom on the vehicle (3σ ellipse, accepted vs rejected fixes) | error vs altitude (vs no vision) | 3σ vs time
Modelled, as in all v2 replays: IMU specific force + TDS Doppler velocity + altimeter (from SPICE truth + noise).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from _guard import require_memory  # noqa: E402

require_memory(15)

import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from run_lvs_benchmark import calib_from_dict  # noqa: E402
from velarya.bench.runner import SequenceConfig, run_sequence  # noqa: E402
from velarya.geometry.terrain import render_view  # noqa: E402
from velarya.matching import get_matcher  # noqa: E402
from velarya.runtime.vision import MatcherHead, NoiseFloorHead, PoseAlignHead, _crop_for_view  # noqa: E402

W = 512
SITES = {
    "lvs": dict(title="Jezero · Perseverance LCAM (LVS)", head="pose_grad", summary="/mnt/mars-trn/v2/results/heads_summary.json"),
    "m2020_rdcam": dict(title="Jezero · Perseverance Rover Down-Look Camera", head="match_sift",
                        summary="/mnt/mars-trn/v2/results_sites/m2020_rdcam_heads.json", att_latency=0.057, sigma_rot=0.5),
    "msl_mardi": dict(title="Gale · Curiosity MARDI", head="match_loftr",
                      summary="/mnt/mars-trn/v2/results_sites/msl_mardi_heads.json", time_offset=-2.9,
                      enhance=True),
}


def load(site):
    cfg = SITES[site]
    if site == "lvs":
        from velarya.bench.m2020 import load_m2020_sequence

        seq = load_m2020_sequence(sclk_fraction="decimal", width=W)
    else:
        from velarya.bench.sites import load_site_sequence

        seq = load_site_sequence(site, width=W, att_latency_s=cfg.get("att_latency", 0.0),
                                 time_offset_s=cfg.get("time_offset", 0.0))
    s = json.load(open(cfg["summary"]))
    cal = s["calibs"]
    c = calib_from_dict(cal["0"] if "0" in cal else cal[0])
    seq.camera = c.camera(W)
    fl = (cal.get("floors_0") or {}).get(cfg["head"]) or (10.0, 1.0)
    if cfg["head"].startswith("match_"):
        h = MatcherHead(seq.terrain, seq.camera, get_matcher(cfg["head"][6:]))
    else:
        h = PoseAlignHead(seq.terrain, seq.camera, sigma_rot_rad=np.radians(cfg.get("sigma_rot", 0.3)),
                          features="grad" if cfg["head"] == "pose_grad" else "lcn")
    return seq, c, NoiseFloorHead(h, fl[0], fl[1], seq.camera.fx), cfg


def u8(x):
    x = np.nan_to_num(x, nan=float(np.nanmean(x)) if np.isfinite(x).any() else 0.0)
    valid = x > 0.02  # exclude no-data borders (e.g. MARDI DRCL's curved black edges) from the stretch
    ref = x[valid] if valid.mean() > 0.2 else x
    lo, hi = np.percentile(ref, [1, 99])
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)


def enhance(x):
    """Display-only local contrast enhancement (LCN, as used internally by the vision heads), masked to
    valid pixels — MARDI frames are hazy, vignetted and low-contrast at altitude."""
    from velarya.head_a.features import lcn

    x = np.asarray(x, np.float64)
    valid = x > 0.02
    y = lcn(np.where(valid, x, np.nan), sigma=24.0)
    y = np.clip(0.5 + 0.18 * y, 0, 1)
    y[~valid] = 0.0
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="lvs", choices=list(SITES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prior", type=float, default=150.0)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--out", default="/mnt/mars-trn/v2/demo")
    ap.add_argument("--still", type=float, default=None,
                    help="render one frame at this fraction of the descent as a PNG (larger fonts) instead of the video")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seq, c, head, cfg = load(args.site)
    sc = SequenceConfig(seed=args.seed, prior_sigma_h=args.prior, map_tie_sigma_m=10.0)
    run = run_sequence(seq, head, c, sc)
    base = run_sequence(seq, None, c, sc)
    nav = [r for r in run["track"] if "sigma_h" in r]
    vis = [r for r in run["track"] if "accepted" in r]
    navb = [r for r in base["track"] if "sigma_h" in r]
    t_first = min(v["t"] for v in vis) - 3.0
    nav = [r for r in nav if r["t"] >= t_first]
    navb = [r for r in navb if r["t"] >= t_first]
    print(f"{args.site}: {len(vis)} real frames, accepted {sum(v['accepted'] for v in vis)}; "
          f"final err {nav[-1]['nav_err_h']:.1f} m (no vision {navb[-1]['nav_err_h']:.1f} m)", flush=True)

    # ---- static map underlay (wide view) ----
    TR = np.array([r["truth_xyz"] for r in nav])
    EST = np.array([r["est_xyz"] for r in nav])
    lo_xy = np.minimum(TR[:, :2].min(0), EST[:, :2].min(0)) - 400
    hi_xy = np.maximum(TR[:, :2].max(0), EST[:, :2].max(0)) + 400
    half = float(max(hi_xy - lo_xy) / 2)
    ctr = (lo_xy + hi_xy) / 2
    big = max(seq.terrain.levels, key=lambda t: t.shape[0] * t.gsd)
    lvl = big.downsample(max(1, int(2 * half / 700 / big.gsd)))
    try:
        sub = lvl.crop(ctr[0], ctr[1], half)
        under = u8(sub.ortho)
        ext = (sub.x0, sub.x0 + sub.shape[1] * sub.gsd, sub.y0 - sub.shape[0] * sub.gsd, sub.y0)
    except ValueError:
        under, ext = None, None

    # ---- per-real-frame panel A/B images: real frame + map rendered at the navigator's estimate ----
    cam = seq.camera
    panels = {}
    for v in vis:
        f = seq.frames[v["frame"]]
        R = c.attitude(f.R_wc_nav)
        Cest = np.array(v["est_xyz"])
        try:
            sub_r = _crop_for_view(seq.terrain, cam, R, Cest, 0.0)
            ren = render_view(sub_r, cam, R, Cest).image if sub_r is not None else np.zeros((cam.height, cam.width))
        except Exception:  # noqa: BLE001
            ren = np.zeros((cam.height, cam.width))
        live = c.image(f.image, cam)
        panels[v["frame"]] = (enhance(live) if cfg.get("enhance") else u8(live), u8(ren))

    # ---- animate ----
    T = np.array([r["t"] for r in nav]) - t_first
    ALT = np.array([r["agl"] for r in nav])
    ERR = np.array([r["nav_err_h"] for r in nav])
    SIG3 = 3 * np.array([r["sigma_h"] for r in nav])
    ERRB = np.array([r["nav_err_h"] for r in navb])
    path = os.path.join(args.out, f"navigation_real_{args.site}.mp4")
    fs = 1.6 if args.still is not None else 1.0
    plt.rcParams.update({"font.size": 10 * fs})
    idx = [int(args.still * (len(nav) - 1))] if args.still is not None else range(len(nav))
    wr = None if args.still is not None else imageio.get_writer(path, fps=args.fps, codec="libx264", quality=8, macro_block_size=None)
    vi = 0
    cur = None
    for i in idx:
        while vi < len(vis) and vis[vi]["t"] <= nav[i]["t"]:
            cur = vis[vi]
            vi += 1
        fig = plt.figure(figsize=(16, 9), dpi=100)
        gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1])
        fig.suptitle(f"{cfg['title']}  ·  AGL {ALT[i]:6.0f} m  ·  "
                     f"error {ERR[i]:5.1f} m (3σ {SIG3[i]:5.1f} m)", fontsize=13 * fs, fontweight="bold")
        ax_real, ax_ren, ax_map = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
        ax_zoom, ax_err, ax_sig = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])
        if cur is not None:
            real, ren = panels[cur["frame"]]
            ax_real.imshow(real, cmap="gray")
            ax_ren.imshow(ren, cmap="gray")
            tag = "ACCEPTED" if cur["accepted"] else f"REJECTED ({cur['reason']})"
            col = "#2ca02c" if cur["accepted"] else "#d62728"
            ax_real.set_title(f"real frame #{cur['frame']}{' (contrast-enhanced)' if cfg.get('enhance') else ''}  ·  fix {tag}",
                              color=col, fontsize=10 * fs)
            ax_ren.set_title("map rendered at the navigator's estimate", fontsize=10 * fs)
        for a in (ax_real, ax_ren):
            a.axis("off")
        # wide map
        if under is not None:
            ax_map.imshow(under, cmap="gray", extent=ext, origin="upper")
        ax_map.plot(TR[: i + 1, 0], TR[: i + 1, 1], "-", color="#2ca02c", lw=1.6, label="truth (SPICE)")
        ax_map.plot(EST[: i + 1, 0], EST[: i + 1, 1], "-", color="#d62728", lw=1.2, label="navigator estimate")
        for v in vis[:vi]:
            if v["fix_xy"] is not None:
                ax_map.plot(*v["fix_xy"], "o" if v["accepted"] else "x", ms=4, mfc="none",
                            mec="#1f77b4" if v["accepted"] else "#ff7f0e", color="#ff7f0e")
        ax_map.set_xlim(ext[0], ext[1]) if ext else None
        ax_map.set_ylim(ext[2], ext[3]) if ext else None
        ax_map.set_xlabel("east (m)", fontsize=9 * fs)
        ax_map.set_ylabel("north (m)", fontsize=9 * fs)
        ax_map.legend(loc="upper right", fontsize=7 * fs)
        ax_map.set_title("map: ○ accepted fix, × rejected", fontsize=10 * fs)
        # zoom on vehicle
        zr = float(np.clip(max(SIG3[i], ERR[i]) * 1.5, 30, 600))
        tx, ty = TR[i, :2]
        ax_zoom.plot(TR[: i + 1, 0], TR[: i + 1, 1], "-", color="#2ca02c", lw=1.4)
        ax_zoom.plot(EST[: i + 1, 0], EST[: i + 1, 1], "-", color="#d62728", lw=1.0)
        P = np.array(nav[i]["P_xy"])
        ev, evec = np.linalg.eigh(P)
        ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1]))
        ax_zoom.add_patch(Ellipse(EST[i, :2], 6 * np.sqrt(ev[1]), 6 * np.sqrt(ev[0]), angle=ang, fill=False,
                                  ec="#d62728", ls="--"))
        for v in vis[:vi][-12:]:
            if v["fix_xy"] is not None:
                ax_zoom.plot(*v["fix_xy"], "o" if v["accepted"] else "x", ms=6, mfc="none",
                             mec="#1f77b4" if v["accepted"] else "#ff7f0e", color="#ff7f0e")
        ax_zoom.plot(tx, ty, "o", color="#2ca02c", ms=8)
        ax_zoom.plot(*EST[i, :2], "o", color="#d62728", ms=6)
        ax_zoom.set_xlim(tx - zr, tx + zr)
        ax_zoom.set_ylim(ty - zr, ty + zr)
        ax_zoom.set_aspect("equal")
        ax_zoom.grid(alpha=0.3)
        ax_zoom.set_xlabel("east (m)", fontsize=9 * fs)
        ax_zoom.set_ylabel("north (m)", fontsize=9 * fs)
        ax_zoom.set_title("zoom: truth (green), estimate + 3σ (red)", fontsize=10 * fs)
        # error vs altitude
        ax_err.plot(ERRB[: i + 1], ALT[: i + 1], "-", color="0.6", lw=1.2, label="no vision (IMU + Doppler + altimeter)")
        ax_err.plot(ERR[: i + 1], ALT[: i + 1], "-", color="#d62728", lw=1.6, label="with real vision")
        ax_err.set_xscale("symlog", linthresh=10)
        ax_err.set_xlim(0, max(ERRB.max(), ERR.max()) * 1.2)
        ax_err.set_ylim(0, ALT.max() * 1.02)
        ax_err.grid(alpha=0.3)
        ax_err.legend(fontsize=8 * fs)
        ax_err.set_xlabel("horizontal error (m)")
        ax_err.set_ylabel("AGL (m)")
        # 3σ vs time
        ax_sig.plot(T[: i + 1], SIG3[: i + 1], "-", color="#9467bd", lw=1.5, label="claimed 3σ")
        ax_sig.plot(T[: i + 1], ERR[: i + 1], "-", color="#d62728", lw=1.0, label="actual error")
        for v in vis[:vi]:
            ax_sig.axvline(v["t"] - t_first, color="#1f77b4" if v["accepted"] else "#ff7f0e", alpha=0.25, lw=0.8)
        ax_sig.set_yscale("log")
        ax_sig.set_xlim(0, T[-1])
        ax_sig.set_ylim(1, max(SIG3.max(), ERR.max()) * 1.5)
        ax_sig.grid(alpha=0.3)
        ax_sig.legend(fontsize=8 * fs)
        ax_sig.set_ylabel("metres", fontsize=10 * fs)
        ax_sig.set_title("claimed 3σ vs actual error", fontsize=10 * fs)
        ax_sig.set_xlabel("time (s)")
        fig.text(0.01, 0.005, "Real: descent images, SPICE truth trajectory and attitude, HiRISE/USGS map.  Modelled: IMU, "
                 "Doppler velocity and altimeter (truth + noise).\nVision head and noise floor fitted on a calibration "
                 "fold.  Vertical lines (right): vision frames, blue accepted, orange rejected.", fontsize=8 * fs, color="0.3")
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        if args.still is not None:
            sp = os.path.join(args.out, f"still_{args.site}.png")
            fig.savefig(sp, dpi=150, bbox_inches="tight")
            print("saved", sp, flush=True)
            return
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        wr.append_data(buf)
        plt.close(fig)
    for _ in range(args.fps * 2):
        wr.append_data(buf)
    wr.close()
    json.dump({"site": args.site, "final_err_m": nav[-1]["nav_err_h"], "final_err_novision_m": navb[-1]["nav_err_h"],
               "accepted": sum(v["accepted"] for v in vis), "frames": len(vis)},
              open(path.replace(".mp4", ".json"), "w"), indent=1)
    print("saved", path, os.path.getsize(path), flush=True)


if __name__ == "__main__":
    main()
