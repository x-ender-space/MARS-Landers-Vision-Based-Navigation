#!/usr/bin/env python
"""Data for the paper figures (DGX): INS-replay tracks for the three real descents (with and without
vision, 5 seeds) and Monte-Carlo landing samples for the three vision-error models. JSON only."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from _guard import require_memory  # noqa: E402

require_memory(15)
import numpy as np  # noqa: E402

from demo_navigation_real import load  # noqa: E402
from velarya.bench.runner import SequenceConfig, run_sequence  # noqa: E402
from velarya.montecarlo import EmpiricalVision, GaussianVision, run_campaign  # noqa: E402

OUT = "/mnt/mars-trn/v2/paper_data"
os.makedirs(OUT, exist_ok=True)
keep = ("t", "agl", "nav_err_h", "sigma_h", "accepted", "reason", "fix_err_h", "est_xyz", "truth_xyz")
for site in ("lvs", "m2020_rdcam", "msl_mardi"):
    seq, c, head, cfg = load(site)
    res = {}
    for name, h in (("vision", head), ("none", None)):
        res[name] = []
        for s in range(5):
            r = run_sequence(seq, h, c, SequenceConfig(seed=s, map_tie_sigma_m=10.0))
            res[name].append([{k: v for k, v in e.items() if k in keep} for e in r["track"]])
        print(site, name, "done", flush=True)
    json.dump(res, open(f"{OUT}/tracks_{site}.json", "w"))

if "--tracks-only" in sys.argv:
    print("DONE", flush=True)
    sys.exit(0)
rows = json.load(open("/mnt/mars-trn/v2/results/heads_rows.json"))
tied = EmpiricalVision.from_rows(rows["pose_grad"], name="tied")
tied.map_tie_sigma_m = 10.0 / np.sqrt(2)
models = {"gaussian_assumption": GaussianVision(), "real_independent": EmpiricalVision.from_rows(rows["pose_grad"]),
          "real_maptie": tied, "real_nadir_baseline": EmpiricalVision.from_rows(rows["nadir_v1"])}
mc = {}
for name, m in models.items():
    R = run_campaign(1000, m)
    mc[name] = [{k: (float(v) if isinstance(v, (int, float, np.floating, np.bool_)) else v) for k, v in r.items()} for r in R]
    print("mc", name, "done", flush=True)
json.dump(mc, open(f"{OUT}/montecarlo.json", "w"))
print("DONE", flush=True)
