#!/usr/bin/env python3
"""Generate the paper's LaTeX tables from the results registry (latest record per experiment).
No numbers are typed by hand. Run: python3 docs/paper/make_tables.py  (stdlib only)."""
import glob
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
REG = os.path.join(ROOT, "..", "..", "results", "registry")
OUT = os.path.join(ROOT, "tables")
os.makedirs(OUT, exist_ok=True)

latest = {}
for p in sorted(glob.glob(os.path.join(REG, "*.json"))):
    r = json.load(open(p))
    if r["name"] not in latest or r["created"] >= latest[r["name"]]["created"]:
        latest[r["name"]] = r


def M(name):
    return latest[name]["metrics"]


def f(x, d=1):
    try:
        if x != x:  # NaN
            return "--"
        return f"{x:.{d}f}"
    except TypeError:
        return "--"


def pct(x):
    return "--" if x is None or x != x else f"{100 * x:.0f}"


def write(name, body):
    open(os.path.join(OUT, name + ".tex"), "w").write(body)
    print("wrote", name)


# ---- single-frame heads, LCAM
rows = [("pose_lcn", "Direct pose alignment (LCN)"), ("pose_grad", "Direct pose alignment (gradient)"),
        ("match_sift", "SIFT + bearing LS"), ("match_lightglue", "LightGlue + bearing LS"),
        ("match_loftr", "LoFTR + bearing LS"), ("match_roma", "RoMa + bearing LS"), ("match_zncc", "ZNCC corners + bearing LS"),
        ("nadir_v1_clay", "Nadir 2-D shift + DINOv2-L lock"), ("nadir_v1", "Nadir 2-D shift")]
b = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
     "Head & $n$ & fix & median & p90 & $<$25\\,m & conf.-wrong & NEES$_{50}$\\\\", "\\midrule"]
for k, lab in rows:
    m = M(f"lvs/heads/{k}")
    b.append(f"{lab} & {m['n_trials']} & {pct(m['fix_rate'])} & {f(m.get('median_m'))} & {f(m.get('p90_m'), 0)} & "
             f"{pct(m.get('frac_lt25'))} & {pct(m['confident_wrong_rate'])} & {f(m['nees_h_median'], 2)}\\\\")
b += ["\\bottomrule", "\\end{tabular}"]
write("tab_heads_lcam", "\n".join(b))

# ---- three cameras, by altitude
sites = [("lvs", "LCAM (Jezero)", ["pose_lcn", "match_sift", "match_loftr"]),
         ("m2020_rdcam", "Down-Look (Jezero)", ["pose_lcn", "match_sift", "match_loftr"]),
         ("msl_mardi", "MARDI (Gale)", ["pose_lcn", "match_loftr"])]
lab = {"pose_lcn": "direct alignment", "match_sift": "SIFT", "match_loftr": "LoFTR"}
bins = ["60-500m", "500-1500m", "1500-4000m", "4000-15000m"]
b = ["\\begin{tabular}{llrrrrrr}", "\\toprule",
     "Camera & Head & $n$ & median & 0.06--0.5 & 0.5--1.5 & 1.5--4 & 4--15 km\\\\", "\\midrule"]
for s, sl, heads in sites:
    for k in heads:
        m = M(f"{s}/heads/{k}")
        ba = m["by_altitude"]
        b.append(f"{sl} & {lab[k]} & {m['n_trials']} & {f(m.get('median_m'))} & "
                 + " & ".join(f(ba.get(x, {}).get('median_m'), 0) for x in bins) + "\\\\")
    b.append("\\midrule" if s != "msl_mardi" else "")
b += ["\\bottomrule", "\\end{tabular}"]
write("tab_sites", "\n".join(x for x in b if x))

# ---- INS replay
seqs = [("LCAM (Jezero)", "lvs/sequence/pose_grad", "lvs/sequence/none", "lvs/sequence/nadir_v1", "direct alignment"),
        ("Down-Look (Jezero)", "m2020_rdcam/sequence/match_sift", "m2020_rdcam/sequence/none", "m2020_rdcam/sequence/pose_lcn", "SIFT"),
        ("MARDI (Gale)", "msl_mardi/sequence/match_loftr", "msl_mardi/sequence/none", None, "LoFTR")]
b = ["\\begin{tabular}{llrrrrr}", "\\toprule",
     "Camera & Vision head & terminal med. & final & claimed $\\sigma$ & NEES & accepted\\\\", "\\midrule"]
for cam, kv, kn, kalt, hl in seqs:
    m = M(kv)
    b.append(f"{cam} & {hl} & {f(m['terminal_median_m'])} & {f(m['final_err_h_m'])} & {f(m['final_sigma_h_m'])} & "
             f"{f(m['terminal_nees_h_mean'])} & {int(m['vision_accepted'])}/{int(m['vision_attempts'])}\\\\")
    if kalt:
        a = M(kalt)
        alt = "nadir 2-D shift" if "nadir" in kalt else "direct alignment"
        b.append(f" & {alt} & {f(a['terminal_median_m'])} & {f(a['final_err_h_m'])} & {f(a['final_sigma_h_m'])} & "
                 f"{f(a.get('terminal_nees_h_mean', float('nan')))} & {int(a['vision_accepted'])}/{int(a['vision_attempts'])}\\\\")
    n = M(kn)
    b.append(f" & none (IMU + Doppler + alt.) & {f(n['terminal_median_m'])} & {f(n['final_err_h_m'])} & "
             f"{f(n['final_sigma_h_m'])} & {f(n.get('terminal_nees_h_mean', float('nan')))} & --\\\\")
    if cam != "MARDI (Gale)":
        b.append("\\midrule")
b += ["\\bottomrule", "\\end{tabular}"]
write("tab_ins", "\n".join(b))

# ---- FM in pose solver
fm = [("lvs/heads/pose_lcn", "LCN only"), ("lvs/heads/pose_lcn_fmrc", "LCN + Mars FM tokens"),
      ("lvs/heads/pose_lcn_fmclay", "LCN + DINOv2-L tokens"), ("lvs/heads/pose_lcn_fmrc_ft", "LCN + fine-tuned adapter"),
      ("lvs/heads/pose_fmrc", "Mars FM tokens only"), ("lvs/heads/pose_fmclay", "DINOv2-L tokens only"),
      ("lvs/heads/pose_fmrc_ft", "Fine-tuned adapter only")]
b = ["\\begin{tabular}{lrrrr}", "\\toprule", "Alignment channels & fix & median & $<$25\\,m & conf.-wrong\\\\", "\\midrule"]
for k, l in fm:
    m = M(k)
    b.append(f"{l} & {pct(m['fix_rate'])} & {f(m.get('median_m'))} & {pct(m.get('frac_lt25'))} & {pct(m['confident_wrong_rate'])}\\\\")
b += ["\\bottomrule", "\\end{tabular}"]
write("tab_fm_pose", "\n".join(b))

# ---- acquisition
meth = [("corr", "FFT correlation"), ("retr_rc", "Mars FM, fp16"), ("retr_clay", "DINOv2-L, fp16"), ("retr_rcft", "Fine-tuned head, fp16"),
        ("retr_rcft_q", "Fine-tuned head, int8-128"), ("retr_rc_q", "Mars FM, int8-128"), ("hyb_rcft", "Fine-tuned + local corr.")]
b = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
     "& \\multicolumn{3}{c}{final median (m)} & \\multicolumn{3}{c}{within 50\\,m (\\%)} & GFLOP\\\\",
     "Prior $\\sigma$ & 1 km & 3 km & 8 km & 1 km & 3 km & 8 km & (3 km)\\\\", "\\midrule"]
for k, l in meth:
    ms = [M(f"lvs/acquisition_v2/{k}@{s}") for s in (1000, 3000, 8000)]
    b.append(f"{l} & " + " & ".join(f(m['final_median_m']) for m in ms) + " & "
             + " & ".join(pct(m['final_lt50']) for m in ms) + f" & {f(ms[1]['gflop_per_query'], 1)}\\\\")
b += ["\\bottomrule", "\\end{tabular}"]
write("tab_acq", "\n".join(b))

# ---- Monte-Carlo
mc = [("mc/gaussian_v1", "Gaussian $\\sigma\\!\\approx\\!2$\\,m assumption"), ("mc/empirical_pose_grad", "Real fixes, independent"),
      ("mc/empirical_pose_grad_maptie", "Real fixes + map-tie bias"), ("mc/empirical_nadir_v1", "Real fixes, nadir 2-D baseline")]
b = ["\\begin{tabular}{lrrrrr}", "\\toprule", "Vision error model & success & P50 & P90 & P99 & NEES\\\\", "\\midrule"]
for k, l in mc:
    m = M(k)
    b.append(f"{l} & {f(100 * m['success_rate'])}\\% & {f(m['miss_p50'])} & {f(m['miss_p90'])} & {f(m['miss_p99'])} & {f(m['nees_h_mean'])}\\\\")
b += ["\\bottomrule", "\\end{tabular}"]
write("tab_mc", "\n".join(b))

# ---- coarse-search (wide prior) ablation
b = ["\\begin{tabular}{lrrr}", "\\toprule", "Coarse stage ($\\sigma=600$\\,m) & median (m) & $<$50\\,m (\\%) & conf.-wrong (\\%)\\\\", "\\midrule"]
for k, l in (("no_search", "none"), ("search_zncc", "ZNCC candidate search"), ("search_fm_rc", "Mars-FM embedding search")):
    m = M(f"lvs/fm_ablation/{k}")
    b.append(f"{l} & {f(m.get('median_m'))} & {pct(m.get('frac_lt50'))} & {pct(m['confident_wrong_rate'])}\\\\")
b += ["\\bottomrule", "\\end{tabular}"]
write("tab_wide", "\n".join(b))
# ---- FM v3 phase 1 (site hold-out)
rows = [("Dense matcher (phase 1)", "Jezero (LCAM+Down-Look)", "Gale (MARDI)", "fm3/jz2gale/msl_mardi"),
        ("Dense matcher (phase 1)", "Gale (MARDI)", "Jezero (LCAM)", "fm3/gale2jz/lvs"),
        ("LoFTR, coarse fine-tuned", "Jezero (LCAM+Down-Look)", "Gale (MARDI)", "fm3/loftr_jz2gale/msl_mardi")]
b = ["\\begin{tabular}{lllrrrrr}", "\\toprule",
     "Model & trained on & tested on & fix & median & $<$25\\,m & INS terminal & NEES\\\\", "\\midrule"]
for lab, tr, te, k in rows:
    m, q = M(k + "/single_frame"), M(k + "/sequence")
    b.append(f"{lab} & {tr} & {te} & {pct(m['fix_rate'])} & {f(m.get('median_m'))} & {pct(m.get('frac_lt25'))} & "
             f"{f(q['terminal_median_m'])} & {f(q['terminal_nees_h_mean'])}\\\\")
b += ["\\bottomrule", "\\end{tabular}"]
write("tab_fm3", "\n".join(b))
json.dump({k: latest[k]["created"] for k in sorted(latest)}, open(os.path.join(OUT, "provenance.json"), "w"), indent=1)
