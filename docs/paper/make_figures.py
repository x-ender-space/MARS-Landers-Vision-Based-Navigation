#!/usr/bin/env python
"""Figures for the paper. Run on the DGX (data + matplotlib there):
    source marstrn_v2.env && python docs/paper/make_figures.py
Every figure is computed from stored result files / re-rendered from data; the only transcribed
numbers are (i) the FM-adaptation evaluation tables (from the adaptation runs' logs) and (ii) the
MARDI time-offset sweep (from diag_time_offset_site.py output), both stated in the captions."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CODE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# Run outputs: the DGX tree when present, otherwise the snapshot committed in results/paper_inputs/.
V2 = os.environ.get("VELARYA_V2_DATA") or (
    "/mnt/mars-trn/v2" if os.path.isdir("/mnt/mars-trn/v2/results") else f"{CODE}/results/paper_inputs")
OUT = os.environ.get("FIG_OUT", f"{CODE}/docs/paper/figs")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, f"{CODE}/scripts/v2")

INK, MUTED, GRID = "#22252b", "#6b7079", "#d9dbe0"
PAL = {"pose": "#b5562b", "pose2": "#d99060", "sift": "#2f6f8f", "loftr": "#4d8f5a", "roma": "#8a6fb0",
       "lightglue": "#7a8f2f", "zncc": "#9a9a9a", "nadir": "#5a5a5a", "nadirclay": "#3a3a3a", "none": "#9aa0a8",
       "vision": "#b5562b", "fm": "#6a4fa0", "clay": "#c9a227", "corr": "#2f6f8f"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 220,
                     "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)
    print("wrote", name, flush=True)


def rows_of(path, key):
    return json.load(open(path))[key]


def errs(rows):
    return np.array([r["err_h"] for r in rows if r["status"] == "fix"], float)


# ---------------------------------------------------------------- fig: pipeline
def fig_pipeline():
    """Orthogonal layout: no connector crosses a box or another connector."""
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.axis("off")
    W, H = 0.15, 0.17
    X = [0.02, 0.22, 0.42, 0.62, 0.82]
    YT, YM, YB = 0.76, 0.43, 0.06
    boxes = {
        "frame": (X[0], YT, "Descent frame\n(real camera)"), "cam": (X[1], YT, "Camera model\n(calibrated)"),
        "head": (X[3], YT, "Vision head\n(align · match)"), "gate": (X[4], YT, "χ² gate +\nfault isolation"),
        "acq": (X[2], YM, "Acquisition\n(retrieval / corr.)"), "render": (X[3], YM, "Map render at\nprior pose"),
        "imu": (X[0], YB, "IMU · Doppler\n· altimeter"), "ins": (X[4], YB, "Error-state\nINS"),
    }
    for k, (x, y, t) in boxes.items():
        ax.add_patch(plt.Rectangle((x, y), W, H, fc="#f3efe9", ec=MUTED, lw=0.8, zorder=2,
                                   ls=(0, (3, 2)) if k == "acq" else "-"))
        ax.text(x + W / 2, y + H / 2, t, ha="center", va="center", fontsize=7.3, color=INK, zorder=3)

    def L(b, side):
        x, y, _ = boxes[b]
        return {"l": (x, y + H / 2), "r": (x + W, y + H / 2), "t": (x + W / 2, y + H), "b": (x + W / 2, y)}[side]

    def arrow(a, b):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9, shrinkA=0, shrinkB=0), zorder=1)

    def line(pts):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=MUTED, lw=0.9, zorder=1, solid_capstyle="butt")

    def lab(x, y, t, ha="center"):
        ax.text(x, y, t, ha=ha, va="center", fontsize=6.3, color=MUTED, zorder=3,
                bbox=dict(fc="white", ec="none", pad=0.6))

    arrow(L("frame", "r"), L("cam", "l"))
    arrow(L("cam", "r"), L("head", "l"))
    lab(0.495, YT + H / 2 + 0.05, "live frame + camera model")
    arrow(L("head", "r"), L("gate", "l"))
    arrow(L("acq", "r"), L("render", "l"))
    lab(X[2] + W / 2, YM + H + 0.04, "only when the prior is wide")
    arrow(L("render", "t"), L("head", "b"))
    lab(X[3] + W / 2 + 0.008, (YM + H + YT) / 2, "reference image\n+ 3-D points", ha="left")
    gx = L("gate", "b")[0]
    arrow(L("gate", "b"), (gx, YB + H))
    lab(gx + 0.005, (YM + YM + H) / 2, "accepted fix", ha="left")
    arrow(L("imu", "r"), L("ins", "l"))
    lab(0.495, YB + H / 2 + 0.045, "specific force, rate, velocity, altitude")
    # prior bus: INS -> acquisition window and render pose
    yb = (YB + H + YM) / 2
    bx = X[4] + 0.035
    line([(bx, YB + H), (bx, yb), (L("acq", "b")[0], yb)])
    arrow((L("acq", "b")[0], yb), L("acq", "b"))
    arrow((L("render", "b")[0], yb), L("render", "b"))
    ax.plot([L("render", "b")[0]], [yb], "o", ms=2.5, color=MUTED, zorder=2)
    lab((L("acq", "b")[0] + bx) / 2 + 0.06, yb - 0.04, "prior (position, covariance)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    save(fig, "fig_pipeline")


# ---------------------------------------------------------------- shared block-diagram helpers
class _Diag:
    def __init__(self, ax, fs=5.7):
        self.ax, self.fs = ax, fs
        self.AR = dict(arrowstyle="-|>", color=MUTED, lw=0.8, shrinkA=0, shrinkB=0)

    def box(self, x0, x1, yc, h, t, out=False, dashed=False):
        self.ax.add_patch(plt.Rectangle((x0, yc - h / 2), x1 - x0, h, fc="#e6eef3" if out else "#f3efe9",
                                        ec=MUTED, lw=0.8, zorder=2, ls=(0, (3, 2)) if dashed else "-"))
        self.ax.text((x0 + x1) / 2, yc, t, ha="center", va="center", fontsize=self.fs, color=INK, zorder=3,
                     linespacing=1.25)

    def arrow(self, a, b):
        self.ax.annotate("", b, a, arrowprops=self.AR, zorder=1)

    def line(self, pts):
        xs, ys = zip(*pts)
        self.ax.plot(xs, ys, color=MUTED, lw=0.8, zorder=1)

    def group(self, x0, x1, y0, y1, title):
        self.ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#eef1f5", ec="#c9ced6", lw=0.6, zorder=0))
        self.ax.text(x0 + 0.1, y1 - 0.1, title, ha="left", va="top", fontsize=self.fs, color=MUTED, style="italic")

    def note(self, x, y, t, ha="center"):
        self.ax.text(x, y, t, ha=ha, va="center", fontsize=self.fs - 0.5, color=MUTED, zorder=3)


def _backbone(d, YC, gy0, gy1, img_label="Image 518²\ndescent frame\nor map render"):
    IMG_LABEL = img_label
    d.group(2.17, 5.5, gy0, gy1, "Mars FM backbone · frozen")
    d.box(0.0, 2.05, YC, 1.25, IMG_LABEL)
    d.box(2.3, 5.4, YC, 1.65, "ViT-L/14 + 4 registers\n24 blocks, d = 1024\n16 heads, MLP 4096\n304.4 M parameters")
    d.box(5.6, 7.55, YC, 0.9, "patch tokens\n37×37×1024")
    d.arrow((2.05, YC), (2.3, YC))
    d.arrow((5.4, YC), (5.6, YC))


A_, B_, C_, D_ = (7.95, 10.95), (11.25, 13.45), (13.7, 15.75), (16.0, 18.05)


def fig_arch_retr():
    """Retrieval head on the Mars FM (optional km-scale acquisition)."""
    fig, ax = plt.subplots(figsize=(7.6, 1.5))
    ax.axis("off")
    d = _Diag(ax)
    YC = 1.2
    _backbone(d, YC, 0.05, 2.65, "Image 518²\nlive frame\nor map tile")
    d.group(7.8, 18.2, 0.05, 2.65, "Retrieval head · 0.66 M parameters")
    d.box(*A_, YC, 1.05, "signed GeM, p = 3\nMLP 1024→512→256\nGELU, ℓ2-norm")
    d.box(*B_, YC, 0.75, "PCA-128, int8")
    d.box(*D_, YC, 0.75, "128-byte\ntile code", out=True)
    d.arrow((7.55, YC), (A_[0], YC))
    d.arrow((A_[1], YC), (B_[0], YC))
    d.arrow((B_[1], YC), (D_[0], YC))
    ax.set_xlim(-0.05, 19.4)
    ax.set_ylim(-0.05, 2.75)
    save(fig, "fig_arch_retr")


def fig_arch_dense():
    """Dense matcher on the Mars FM (next step)."""
    fig, ax = plt.subplots(figsize=(7.6, 2.55))
    ax.axis("off")
    d = _Diag(ax)
    YC, YF, YS = 4.0, 2.45, 0.85
    _backbone(d, YC, 2.75, 5.3, "Image\n518² → ViT\n512² → CNN")
    d.group(7.8, 18.2, 0.05, 5.0, "Dense matcher (next step) · 1.14 M trainable parameters")
    bx = 7.72
    d.line([(7.55, YC), (bx, YC)])
    d.line([(bx, YF), (bx, YC)])
    d.box(*A_, YC, 0.8, "MLP 1024→512→256\nGELU, ℓ2-norm")
    d.box(*B_, YC, 0.8, "coarse features\n37×37×256")
    d.box(*C_, YC, 0.8, "dual-softmax,\nmutual NN")
    d.box(*D_, YC, 0.8, "coarse\nmatches", out=True)
    d.arrow((bx, YC), (A_[0], YC))
    for p_, q_ in ((A_, B_), (B_, C_), (C_, D_)):
        d.arrow((p_[1], YC), (q_[0], YC))
    d.box(*A_, YF, 0.8, "Conv 1×1, 1024→96\nupsample 37→128")
    d.box(*A_, YS, 1.25, "CNN stem, 512² input\nConv 5×5/2, 1→32\nConv 3×3/2, 32→64\nConv 3×3, 64→64")
    ym = (YF + YS) / 2
    d.box(*B_, ym, YF - YS + 0.9, "fusion\nConv 3×3\n160→128\nGELU\nConv 3×3\n128→128\nℓ2-norm")
    d.box(*C_, ym, 1.05, "fine features\n128×128×128\nstride 4 px")
    d.box(*D_, ym, 1.25, "soft-argmax,\n7×7 window\n→ sub-pixel\nmatch + σ²", out=True)
    d.arrow((bx, YF), (A_[0], YF))
    d.arrow((A_[1], YF), (B_[0], YF))
    d.arrow((A_[1], YS), (B_[0], YS))
    d.arrow((B_[1], ym), (C_[0], ym))
    d.arrow((C_[1], ym), (D_[0], ym))
    xd = (D_[0] + D_[1]) / 2
    d.arrow((xd, YC - 0.4), (xd, ym + 0.625))
    ax.text(xd - 0.1, (YC - 0.4 + ym + 0.625) / 2, "window\ncentres", fontsize=d.fs - 0.5, color=MUTED, ha="right", va="center")
    d.line([(1.025, YC - 0.625), (1.025, YS), (A_[0] - 0.01, YS)])
    d.arrow((A_[0] - 0.2, YS), (A_[0], YS))
    ax.set_xlim(-0.05, 19.4)
    ax.set_ylim(-0.05, 5.4)
    save(fig, "fig_arch_dense")


def fig_vision_heads():
    """The two vision heads of the selected navigation chain."""
    fig, ax = plt.subplots(figsize=(7.6, 3.1))
    ax.axis("off")
    d = _Diag(ax)
    c0, c1, c2, c3, c4 = (-0.05, 2.75), (3.05, 5.75), (6.05, 10.05), (10.35, 13.65), (13.95, 18.05)
    # (a) direct alignment
    ya1, ya2 = 5.55, 4.2
    d.group(-0.15, 18.2, 3.5, 6.75, "(a) Direct 6-DoF pose alignment · used on LCAM · no learned weights")
    d.box(*c0, ya1, 0.8, "live frame\n(calibrated camera)")
    d.box(*c0, ya2, 0.8, "map render at prior\nimage + 3-D points")
    d.box(*c1, ya1, 0.8, "LCN feature image\n(live)")
    d.box(*c1, ya2, 0.8, "LCN feature image\n(reference)")
    ym = (ya1 + ya2) / 2
    d.box(*c2, ym, 2.15, "robust Levenberg–Marquardt\non the 6-DoF pose\nHuber weights, prior Λ\n4-level pyramid\nmulti-hypothesis ZNCC seeds")
    d.box(*c3, ym, 1.0, "6-DoF pose\ncovariance (H + Λ)⁻¹\nwith κ-inflated H")
    d.box(*c4, ym, 1.0, "+ fitted noise floor\n→ horizontal fix\nto gate and filter", out=True)
    d.arrow((c0[1], ya1), (c1[0], ya1))
    d.arrow((c0[1], ya2), (c1[0], ya2))
    d.arrow((c1[1], ya1), (c2[0], ya1))
    d.arrow((c1[1], ya2), (c2[0], ya2))
    d.arrow((c2[1], ym), (c3[0], ym))
    d.arrow((c3[1], ym), (c4[0], ym))
    # (b) matcher + bearing solver
    yb1, yb2 = 2.2, 0.85
    d.group(-0.15, 18.2, 0.15, 3.35, "(b) Matcher + known-attitude bearing solver · SIFT on Down-Look, LoFTR on MARDI")
    d.box(*c0, yb1, 0.8, "live frame\n(calibrated camera)")
    d.box(*c0, yb2, 0.8, "map render at prior\nimage + 3-D points")
    ymb = (yb1 + yb2) / 2
    d.box(*c1, ymb, 2.15, "SIFT (classical)\nor LoFTR\n(published\nweights)")
    d.box(*c2, ymb, 1.0, "matches live ↔ reference\nreference pixel → 3-D point\nlive pixel → bearing b")
    d.box(*c3, ymb, 1.0, "bearing least squares\nP = I − b bᵀ\nattitude known")
    d.box(*c4, ymb, 1.0, "+ fitted noise floor\n→ horizontal fix\nto gate and filter", out=True)
    d.arrow((c0[1], yb1), (c1[0], yb1))
    d.arrow((c0[1], yb2), (c1[0], yb2))
    d.arrow((c1[1], ymb), (c2[0], ymb))
    d.arrow((c2[1], ymb), (c3[0], ymb))
    d.arrow((c3[1], ymb), (c4[0], ymb))
    ax.set_xlim(-0.2, 18.3)
    ax.set_ylim(0.05, 6.85)
    save(fig, "fig_vision_heads")


# ---------------------------------------------------------------- fig: geometry (real vs renders at truth)
def fig_geometry():
    from velarya.bench.m2020 import load_m2020_sequence
    from velarya.bench.sites import load_site_sequence
    from velarya.geometry.terrain import render_view
    from velarya.runtime.vision import NadirTranslationHead, _crop_for_view  # noqa: F401
    from run_lvs_benchmark import calib_from_dict
    from scipy.ndimage import zoom

    def u8(x):
        x = np.nan_to_num(x, nan=float(np.nanmean(x)))
        v = x[x > 0.02] if (x > 0.02).mean() > 0.2 else x
        lo, hi = np.percentile(v, [1, 99])
        return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)

    cases = [("lvs", "Jezero · LCAM", 0.5), ("m2020_rdcam", "Jezero · Down-Look", 0.6), ("msl_mardi", "Gale · MARDI", 0.15)]
    fig, axs = plt.subplots(3, 3, figsize=(7.2, 6.4))
    for r, (site, lab, frac) in enumerate(cases):
        if site == "lvs":
            seq = load_m2020_sequence(sclk_fraction="decimal", width=512)
            cal = json.load(open(f"{V2}/results/heads_summary.json"))["calibs"]
        else:
            kw = {"m2020_rdcam": dict(att_latency_s=0.057), "msl_mardi": dict(time_offset_s=-2.9)}[site]
            seq = load_site_sequence(site, width=512, **kw)
            cal = json.load(open(f"{V2}/results_sites/{site}_heads.json"))["calibs"]
        c = calib_from_dict(cal["0"])
        cam = c.camera(512)
        seq.camera = cam
        cand = [i for i, f in enumerate(seq.frames) if (1200 if site != "msl_mardi" else 600) < f.agl < 3000]
        f = seq.frames[cand[int(len(cand) * frac)]]
        R = c.attitude(f.R_wc_nav)
        live = c.image(f.image, cam)
        sub = _crop_for_view(seq.terrain, cam, R, f.C_true, 0.0)
        ren = render_view(sub, cam, R, f.C_true).image
        # naive nadir, north-up crop at truth (equirectangular-style square footprint), for contrast
        half = (f.agl) * (cam.cx + 0.5) / cam.fx
        sq = seq.terrain.crop(f.C_true[0], f.C_true[1], half, 2 * half / 512)
        nad = zoom(sq.ortho, 512 / sq.ortho.shape[0], order=1)[:512, :512]
        for k, (im, t) in enumerate([(live, "real frame"), (nad, "nadir north-up crop at truth"),
                                     (ren, "camera-frame render at truth")]):
            ax = axs[r, k]
            ax.imshow(u8(im) if site != "msl_mardi" or k != 0 else _enh(im), cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if r == 0:
                ax.set_title(t, fontsize=8.5, color=INK)
        axs[r, 0].set_ylabel(f"{lab}\nAGL {f.agl:.0f} m", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig_geometry")


def _enh(x):
    from velarya.head_a.features import lcn

    v = x > 0.02
    y = lcn(np.where(v, x, np.nan), sigma=24.0)
    y = np.clip(0.5 + 0.18 * y, 0, 1)
    y[~v] = 0
    return y


# ---------------------------------------------------------------- fig: time bases
def fig_timing():
    import spiceypy as sp

    from velarya.bench.m2020 import load_spice, M2020Paths

    load_spice(M2020Paths())
    files = sorted(f for f in os.listdir("/mnt/mars-trn/corpus/raw/m2020_lcam") if f.startswith("ELM_") and f.endswith(".png"))  # skip macOS ._ files
    dec, tic = [], []
    for fn in files:
        b = fn.split("_")
        sec, frac = int(b[2]), b[3][:3]
        tic.append(sp.scs2e(-168, f"{sec}.{frac}"))
        dec.append(sp.scs2e(-168, f"{sec}.{int(round(int(frac) / 1000 * 65536))}"))
    dec, tic = np.unique(dec), np.unique(tic)  # one entry per frame
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
    n = 30
    axs[0].plot(np.diff(tic)[:n], "o-", ms=3, color=PAL["none"], label="fraction read as 1/65536 ticks")
    axs[0].plot(np.diff(dec)[:n], "o-", ms=3, color=PAL["pose"], label="fraction read as decimal seconds")
    axs[0].set_xlabel("frame index")
    axs[0].set_ylabel("inter-frame interval (s)")
    axs[0].legend(fontsize=7)
    axs[0].set_title("(a) LCAM frame cadence", fontsize=9)
    dt = [-4, -3.6, -3.4, -3.2, -3, -2.8, -2.6, -2.4, -2, -1, 0, 1, 2, 3, 4]
    sc = [0.176, 0.215, 0.237, 0.288, 0.321, 0.326, 0.285, 0.269, 0.212, 0.118, 0.094, 0.080, 0.084, 0.076, 0.077]
    axs[1].plot(dt, sc, "o-", ms=3, color=PAL["loftr"])
    axs[1].axvline(-2.9, color=MUTED, ls="--", lw=0.8)
    axs[1].set_xlabel("image-time offset Δt (s)")
    axs[1].set_ylabel("mean ZNCC, real vs render")
    axs[1].set_title("(b) MARDI image-time offset", fontsize=9)
    fig.tight_layout()
    save(fig, "fig_timing")


# ---------------------------------------------------------------- fig: single-frame heads (LCAM)
def fig_heads():
    R = json.load(open(f"{V2}/results/heads_rows.json"))
    names = [("pose_lcn", "direct alignment (LCN)", PAL["pose"]), ("pose_grad", "direct alignment (grad.)", PAL["pose2"]),
             ("match_sift", "SIFT", PAL["sift"]), ("match_lightglue", "LightGlue", PAL["lightglue"]),
             ("match_loftr", "LoFTR", PAL["loftr"]), ("match_roma", "RoMa", PAL["roma"]),
             ("nadir_v1_clay", "nadir 2-D shift + DINOv2-L lock", PAL["nadirclay"]), ("nadir_v1", "nadir 2-D shift", PAL["nadir"])]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    xs = np.logspace(0, 3.6, 300)
    for k, lab, col in names:
        rows = R[k]
        e = errs(rows)
        n = len(rows)
        axs[0].plot(xs, [np.sum(e <= x) / n for x in xs], color=col, lw=1.4, label=lab)
    axs[0].set_xscale("log")
    axs[0].set_xlabel("horizontal error (m)")
    axs[0].set_ylabel("fraction of trials with a fix ≤ error")
    axs[0].set_title("(a) LCAM single-frame fixes, held-out frames", fontsize=9)
    axs[0].legend(fontsize=6.3, loc="upper left")
    bins = [(60, 500), (500, 1500), (1500, 4000), (4000, 15000)]
    labs = ["0.06–0.5", "0.5–1.5", "1.5–4", "4–15"]
    sel = [("pose_lcn", PAL["pose"], "direct alignment (LCN)"), ("match_sift", PAL["sift"], "SIFT"),
           ("match_loftr", PAL["loftr"], "LoFTR"), ("nadir_v1_clay", PAL["nadirclay"], "nadir 2-D + DINOv2-L lock")]
    w = 0.2
    for j, (k, col, blab) in enumerate(sel):
        med = []
        for lo, hi in bins:
            e = [r["err_h"] for r in R[k] if r["status"] == "fix" and lo <= r["agl"] < hi]
            med.append(np.median(e) if e else np.nan)
        axs[1].bar(np.arange(4) + (j - 1.5) * w, med, w, color=col, label=blab)
    axs[1].legend(fontsize=6.3, loc="upper left")
    axs[1].set_yscale("log")
    axs[1].set_ylim(3, 1e4)
    axs[1].set_xticks(range(4))
    axs[1].set_xticklabels(labs)
    axs[1].set_xlabel("altitude above ground (km)")
    axs[1].set_ylabel("median error (m)")
    axs[1].set_title("(b) by altitude", fontsize=9)
    fig.tight_layout()
    save(fig, "fig_heads")


# ---------------------------------------------------------------- fig: three cameras by altitude
def fig_sites():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    bins = [(60, 500), (500, 1500), (1500, 4000), (4000, 15000)]
    labs = ["0.06–0.5", "0.5–1.5", "1.5–4", "4–15"]
    sets = [("LCAM (Jezero)", f"{V2}/results/heads_rows.json", [("pose_lcn", "direct alignment", PAL["pose"]), ("match_sift", "SIFT", PAL["sift"]), ("match_loftr", "LoFTR", PAL["loftr"])]),
            ("Down-Look (Jezero)", f"{V2}/results_sites/m2020_rdcam_rows.json", [("pose_lcn", "direct alignment", PAL["pose"]), ("match_sift", "SIFT", PAL["sift"]), ("match_loftr", "LoFTR", PAL["loftr"])]),
            ("MARDI (Gale)", f"{V2}/results_sites/msl_mardi_rows.json", [("pose_lcn", "direct alignment", PAL["pose"]), ("match_loftr", "LoFTR", PAL["loftr"])])]
    for ax, (title, path, heads) in zip(axs, sets):
        R = json.load(open(path))
        w = 0.8 / len(heads)
        for j, (k, lab, col) in enumerate(heads):
            med = []
            for lo, hi in bins:
                e = [r["err_h"] for r in R[k] if r["status"] == "fix" and lo <= r["agl"] < hi]
                med.append(np.median(e) if e else np.nan)
            ax.bar(np.arange(4) + (j - (len(heads) - 1) / 2) * w, med, w, color=col, label=lab)
        ax.set_yscale("log")
        ax.set_xticks(range(4))
        ax.set_xticklabels(labs, fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("AGL (km)")
    axs[0].set_ylabel("median single-frame error (m)")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "fig_sites")


# ---------------------------------------------------------------- fig: INS replay
def fig_ins():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharex=False)
    for ax, (site, title) in zip(axs, [("lvs", "LCAM · Jezero · direct alignment (grad.)"),
                                       ("m2020_rdcam", "Down-Look · Jezero · SIFT"), ("msl_mardi", "MARDI · Gale · LoFTR")]):
        T = json.load(open(f"{V2}/paper_data/tracks_{site}.json"))
        for name, col in (("none", PAL["none"]), ("vision", PAL["vision"])):
            curves = []
            for tr in T[name]:
                nav = [e for e in tr if "sigma_h" in e and e["agl"] > 0]
                curves.append((np.array([e["agl"] for e in nav]), np.array([e["nav_err_h"] for e in nav])))
            grid = np.linspace(min(c[0].min() for c in curves), max(c[0].max() for c in curves), 200)
            ys = np.array([np.interp(grid, c[0][::-1], c[1][::-1]) for c in curves])
            ax.fill_betweenx(grid, ys.min(0), ys.max(0), color=col, alpha=0.18, lw=0)
            ax.plot(np.median(ys, 0), grid, color=col, lw=1.4, label="with real vision" if name == "vision" else "no vision")
        ax.set_xscale("log")
        ax.set_xlabel("horizontal error (m)")
        ax.set_title(title, fontsize=8)
        ax.set_ylim(0, None)
    axs[0].set_ylabel("altitude above ground (m)")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "fig_ins")


# ---------------------------------------------------------------- fig: FM roles
def fig_fm():
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    models = ["DINOv2-L", "MAE", "DINO", "DINOv2 recipe", "+ iBOT", "+ descent aug."]
    hard = [46.0, 4.2, 9.6, 62.5, 56.8, 64.5]
    c10 = [35.1, np.nan, np.nan, 30.5, 24.0, 34.4]
    x = np.arange(len(models))
    axs[0].bar(x - 0.2, hard, 0.4, color="#3f7f9f", label="same-modal hard-aug R@1")
    axs[0].bar(x + 0.2, c10, 0.4, color=PAL["fm"], label="cross-modal R@1, C=10")
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(models, fontsize=6.5, rotation=30, ha="right")
    axs[0].set_ylabel("%")
    axs[0].set_ylim(0, 85)
    axs[0].legend(fontsize=6.2, loc="upper left")
    axs[0].set_title("(a) adaptation lineage (2000-tile gallery)", fontsize=8)
    S = json.load(open(f"{V2}/results/fm_in_pose_summary.json"))
    Sft = json.load(open(f"{V2}/results/fm_in_pose_ft_summary.json"))
    base = json.load(open(f"{V2}/results/heads_summary.json"))["summary"]["pose_lcn"]
    items = [("LCN", base), ("LCN + Mars FM", S["pose_lcn_fmrc"]), ("LCN + DINOv2-L", S["pose_lcn_fmclay"]),
             ("LCN + adapter", Sft["pose_lcn_fmrc_ft"]), ("Mars FM", S["pose_fmrc"]), ("DINOv2-L", S["pose_fmclay"]), ("adapter", Sft["pose_fmrc_ft"])]
    cols = [PAL["pose"]] + [PAL["fm"]] * 3 + ["#b9a5d6"] * 3
    axs[1].barh([k for k, _ in items][::-1], [v["median_m"] for _, v in items][::-1], color=cols[::-1])
    for yy, (_, v) in enumerate(items[::-1]):
        axs[1].text(v["median_m"] * 1.03, yy, f"{v['median_m']:.0f}", va="center", fontsize=6.5, color=INK)
    axs[1].set_xlim(0, 175)
    axs[1].tick_params(axis="y", labelsize=7)
    axs[1].set_xlabel("median single-frame error (m)")
    axs[1].set_title("(b) FM tokens as alignment channels", fontsize=8)
    A = json.load(open(f"{V2}/results/acquisition_v2_summary.json"))
    meths = [("corr", "correlation", PAL["corr"]), ("retr_rc", "Mars FM fp16", PAL["fm"]), ("retr_clay", "DINOv2-L fp16", PAL["clay"]),
             ("retr_rcft", "ft head fp16", PAL["pose"]), ("retr_rcft_q", "ft head int8-128", PAL["pose2"]), ("retr_rc_q", "Mars FM int8-128", "#b9a5d6")]
    for i, sg in enumerate([1000, 3000, 8000]):
        for j, (k, lab, col) in enumerate(meths):
            v = A["results"][f"{k}@{sg}"]["final_lt50"]
            axs[2].bar(i + (j - 2.5) * 0.13, v * 100, 0.13, color=col, label=lab if i == 0 else None)
    axs[2].set_xticks(range(3))
    axs[2].set_xticklabels(["σ=1 km", "σ=3 km", "σ=8 km"], fontsize=7)
    axs[2].set_ylabel("final fix within 50 m (%)")
    axs[2].set_ylim(0, 100)
    axs[2].legend(fontsize=5.6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    axs[2].set_title("(c) km-scale acquisition", fontsize=8)
    fig.tight_layout()
    save(fig, "fig_fm")


# ---------------------------------------------------------------- fig: storage/compute + embedding coverage
def fig_storage():
    A = json.load(open(f"{V2}/results/acquisition_v2_summary.json"))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    pr = A["products"]
    bands = list(pr)
    x = np.arange(len(bands))
    axs[0].bar(x - 0.27, [pr[b]["map_MB"] for b in bands], 0.27, color=PAL["corr"], label="ortho map (uint8)")
    axs[0].bar(x, [pr[b]["db_rc_fp16_MB"] for b in bands], 0.27, color=PAL["fm"], label="embeddings fp16 (1024-d)")
    axs[0].bar(x + 0.27, [pr[b]["db_rcft_int8_MB"] for b in bands], 0.27, color=PAL["pose"], label="embeddings int8 (128 B)")
    axs[0].set_yscale("log")
    axs[0].set_xticks(x)
    axs[0].set_xticklabels([f"{int(b.split('-')[0]) / 1000:.1f}–{int(b.split('-')[1]) / 1000:.1f}" for b in bands], fontsize=7)
    axs[0].set_xlabel("altitude band (km AGL)")
    axs[0].set_ylabel("onboard size, 20×20 km site (MB)")
    axs[0].legend(fontsize=6.5)
    axs[0].set_title("(a) per altitude band, measured", fontsize=8)
    area = 1.448e14  # Mars surface (m²)
    tile = np.logspace(2, 4, 50)  # tile side (m)
    emb = area / tile**2 * 128 / 1e9
    for gsd, ls in ((5, "-"), (20, "--"), (100, ":")):
        axs[1].axhline(area / gsd**2 / 1e9, color=PAL["corr"], ls=ls, lw=1, label=f"image map {gsd} m/px")
    axs[1].plot(tile, emb, color=PAL["pose"], lw=1.6, label="128-B embedding per tile")
    axs[1].set_xscale("log")
    axs[1].set_yscale("log")
    axs[1].set_xlabel("embedding tile side (m)")
    axs[1].set_ylabel("global Mars coverage (GB)")
    axs[1].legend(fontsize=6.5)
    axs[1].set_title("(b) whole-planet coverage, analytic", fontsize=8)
    fig.tight_layout()
    save(fig, "fig_storage")


# ---------------------------------------------------------------- fig: Monte-Carlo
def fig_mc():
    M = json.load(open(f"{V2}/paper_data/montecarlo.json"))
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    lab = {"gaussian_assumption": ("Gaussian σ≈2 m assumption", PAL["none"]),
           "real_independent": ("real fixes, independent", PAL["pose2"]),
           "real_maptie": ("real fixes + map-tie bias", PAL["pose"]),
           "real_nadir_baseline": ("real fixes, nadir 2-D baseline", PAL["nadir"])}
    xs = np.logspace(-1, 2.6, 300)
    for k, (l, col) in lab.items():
        m = np.array([r["miss"] for r in M[k]])
        succ = np.mean([r["success"] for r in M[k]])
        ax.plot(xs, [np.mean(m <= x) for x in xs], color=col, lw=1.4, label=f"{l} ({100 * succ:.1f} %)")
    ax.axvline(50, color=MUTED, ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("landing miss to aimpoint (m)")
    ax.set_ylabel("fraction of 1000 trials")
    ax.legend(fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, frameon=False)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    save(fig, "fig_montecarlo")


# ---------------------------------------------------------------- fig: demo frame
def fig_demo():
    """Still frame rendered by scripts/v2/demo_navigation_real.py --site m2020_rdcam --still 0.6 (paper-size fonts)."""
    import shutil

    shutil.copy(f"{V2}/demo/still_m2020_rdcam.png", f"{OUT}/fig_demo.png")
    print("wrote fig_demo", flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["pipeline", "vision_heads", "arch_retr", "arch_dense", "geometry", "timing", "heads", "sites", "ins", "fm", "storage", "mc", "demo"]
    for w in which:
        try:
            globals()[f"fig_{w}"]()
        except Exception as e:  # noqa: BLE001
            print("FAILED", w, repr(e), flush=True)
