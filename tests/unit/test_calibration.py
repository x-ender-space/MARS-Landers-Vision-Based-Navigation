from __future__ import annotations

import numpy as np

from velarya.synth.atmosphere.descent import AtmoParams, descent_atmosphere
from velarya.synth.calibration.fit import fit_atmosphere
from velarya.synth.calibration.metrics import (
    domain_classifier_auc,
    gap_metric,
    histogram_distance,
)
from velarya.synth.calibration.transfer import evaluate_transfer


def test_fit_atmosphere_recovers_known_tau():
    rng = np.random.default_rng(0)
    surface = 0.3 + 0.3 * rng.random((48, 48))
    alt = 3000.0
    tau_true, air_true = 0.9, 0.25
    real = descent_atmosphere(surface, alt, AtmoParams(tau_total=tau_true, airlight=(air_true,)))

    res = fit_atmosphere(real, surface, alt, tau0=0.4, airlight0=0.1)
    assert res.gap < 1e-2
    assert abs(res.tau_total - tau_true) < 0.15


def test_domain_classifier_auc_low_for_same_dist_high_for_different():
    rng = np.random.default_rng(1)
    same_a = [0.5 + 0.1 * rng.normal(size=(32, 32)) for _ in range(8)]
    same_b = [0.5 + 0.1 * rng.normal(size=(32, 32)) for _ in range(8)]
    auc_same = domain_classifier_auc(same_a, same_b)
    # very different: different mean + texture
    diff = [0.9 + 0.5 * rng.normal(size=(32, 32)) for _ in range(8)]
    auc_diff = domain_classifier_auc(same_a, diff)
    assert auc_same < auc_diff
    assert auc_diff > 0.8  # trivially separable


def test_gap_metric_smaller_for_similar():
    rng = np.random.default_rng(2)
    a = 0.5 + 0.1 * rng.normal(size=(32, 32))
    similar = a + 0.001 * rng.normal(size=(32, 32))
    different = 0.9 + 0.4 * rng.normal(size=(32, 32))
    assert gap_metric(a, similar) < gap_metric(a, different)
    assert histogram_distance(a, a) == 0.0


def test_transfer_report_budget():
    good = evaluate_transfer([2.0, 3.0, 4.0, 5.0], budget_3sigma_m=10.0)
    assert good.within_budget
    bad = evaluate_transfer([2.0, 3.0, 40.0, 50.0], budget_3sigma_m=10.0)
    assert not bad.within_budget
