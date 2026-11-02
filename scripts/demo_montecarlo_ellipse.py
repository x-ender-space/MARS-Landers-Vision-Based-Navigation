#!/usr/bin/env python
"""Capabilities demo — the 1000-trial Monte-Carlo landing ellipse (one figure).

Scatters every dispersed-trial touchdown point relative to the aimpoint, colours vision-available vs
vision-outage, and overlays the P50/P90/P99 miss circles. This is the statistical 'it lands where we
aim, 1000x' picture. Writes montecarlo_ellipse.png."""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from montecarlo_edl import trial

N = 1000
R = [trial(s) for s in range(N)]
off = np.array([r["off"] for r in R]); succ = np.array([r["success"] for r in R])
vlost = np.array([r["vis_lost"] for r in R]); miss = np.hypot(off[:, 0], off[:, 1])
p50, p90, p99 = np.percentile(miss, [50, 90, 99])

fig, ax = plt.subplots(figsize=(7.2, 7.2), dpi=130)
ok = succ & ~vlost
ax.scatter(off[ok, 0], off[ok, 1], s=10, c="#1f77b4", alpha=0.55, label=f"vision-available ({ok.sum()})")
ax.scatter(off[vlost, 0], off[vlost, 1], s=14, c="#ff7f0e", alpha=0.7, label=f"vision-outage ({vlost.sum()})")
bad = ~succ
ax.scatter(off[bad, 0], off[bad, 1], s=26, c="#d62728", marker="x", label=f"failure ({bad.sum()})")
for r, c, ls in [(p50, "#2ca02c", "-"), (p90, "#9467bd", "--"), (p99, "#8c564b", ":")]:
    ax.add_patch(plt.Circle((0, 0), r, fill=False, ec=c, ls=ls, lw=1.8))
ax.plot(0, 0, "k*", ms=16, label="aimpoint")
lim = max(np.percentile(miss, 97.5)*1.3, 6)
ax.text(0.02, 0.98, f"N=1000 dispersed EDL trials\nsuccess {100*succ.mean():.1f}%\n"
        f"P50 {p50:.1f} m   P90 {p90:.1f} m   P99 {p99:.1f} m", transform=ax.transAxes,
        va="top", ha="left", fontsize=10, bbox=dict(fc="white", ec="0.6", alpha=0.9))
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal"); ax.grid(alpha=0.3)
ax.set_xlabel("East miss (m)"); ax.set_ylabel("North miss (m)")
ax.set_title("Mars precision-landing — Monte-Carlo touchdown dispersion", fontweight="bold")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout(); OUT = "/mnt/mars-trn/corpus/montecarlo_ellipse.png"; fig.savefig(OUT)
print("saved", OUT, os.path.getsize(OUT), "bytes | P50/P90/P99 =", round(p50, 1), round(p90, 1), round(p99, 1))
