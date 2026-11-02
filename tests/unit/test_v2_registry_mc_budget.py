"""Results registry, Monte-Carlo vision models, compute budget."""

import json

import numpy as np

from velarya.flight.compute_budget import ASSUMED_GFLOPS, budget_table, pipelines, vit_l14_518
from velarya.montecarlo import EmpiricalVision, GaussianVision, campaign_stats, run_campaign
from velarya.registry import RunRecord, compare, latest, load_runs, record_run


def test_registry_roundtrip(tmp_path):
    p = record_run(RunRecord("lvs/heads/x", {"median_m": 3.2, "arr": np.arange(3)}, config={"a": 1}), tmp_path)
    record_run(RunRecord("lvs/heads/y", {"median_m": 9.0}), tmp_path)
    rec = json.loads(p.read_text())
    assert rec["metrics"]["arr"] == [0, 1, 2] and "git_commit" in rec and rec["host"]
    assert len(load_runs(tmp_path, "lvs/heads")) == 2
    assert latest("lvs/heads/y", tmp_path)["metrics"]["median_m"] == 9.0
    assert "lvs/heads/x" in compare("lvs/heads", ["median_m"], tmp_path)


def test_gaussian_campaign_matches_v1_regime():
    st = campaign_stats(run_campaign(25, GaussianVision()))
    assert st["success_rate"] >= 0.9
    assert st["miss_p50"] < 3.0


def test_empirical_vision_resamples_by_altitude():
    rows = [{"agl": 300.0, "status": "fix", "err_h": 2.0, "sigma_h": 2.0}] * 10 + \
           [{"agl": 3000.0, "status": "fix", "err_h": 500.0, "sigma_h": 5.0}] * 10
    m = EmpiricalVision.from_rows(rows)
    rng = np.random.default_rng(0)
    lo = [np.linalg.norm(m.sample(rng, 320.0).err_xy) for _ in range(20)]
    hi = [np.linalg.norm(m.sample(rng, 2900.0).err_xy) for _ in range(20)]
    assert max(lo) < 3 and min(hi) > 400


def test_confident_wrong_vision_hurts_landing():
    bad = [{"agl": a, "status": "fix", "err_h": 300.0, "sigma_h": 5.0} for a in np.linspace(250, 4000, 40)]
    st = campaign_stats(run_campaign(15, EmpiricalVision.from_rows(bad)))
    good = campaign_stats(run_campaign(15, GaussianVision()))
    assert st["vision_accept_rate"] < good["vision_accept_rate"]


def test_compute_budget_orders():
    assert 5e11 < vit_l14_518() < 2e12
    p = {x.name: x.gflops for x in pipelines()}
    assert p["v3 pose-align (geometry only)"] * 100 < p["FM ViT-L/14 embedding (1 frame)"]
    assert "rad-hard" in budget_table(ASSUMED_GFLOPS)
