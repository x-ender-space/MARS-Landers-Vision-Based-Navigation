"""Filter-consistency + confidence-calibration validation (TRN §12).

Standard aerospace estimator checks, all pure simulation (no data):
- NEES (normalized estimation error squared): averaged over Monte-Carlo runs, a *consistent*
  filter has ANEES ~ state dimension, within chi-square bounds. Too low = overconfident-
  pessimistic; too high = optimistic (covariance lies). The latter is the dangerous one.
- Reliability curve: bins predicted confidence vs empirical correctness, for the calibrated-
  confidence requirement (a confident wrong fix must never happen).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2


def nees(error: np.ndarray, cov: np.ndarray) -> float:
    """Normalized estimation error squared: e^T P^-1 e."""
    return float(error @ np.linalg.solve(cov, error))


def anees(errors: list[np.ndarray], covs: list[np.ndarray]) -> float:
    """Average NEES over runs/steps."""
    return float(np.mean([nees(e, c) for e, c in zip(errors, covs, strict=True)]))


def anees_chi2_bounds(dim: int, n_runs: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided chi-square consistency interval for ANEES of a consistent filter.

    For N runs of a dim-state filter, N*ANEES ~ chi2(N*dim); divide the interval by N.
    """
    lo = chi2.ppf(alpha / 2, n_runs * dim) / n_runs
    hi = chi2.ppf(1 - alpha / 2, n_runs * dim) / n_runs
    return float(lo), float(hi)


def reliability_curve(
    confidences: np.ndarray, correct: np.ndarray, *, n_bins: int = 5
) -> list[tuple[float, float, int]]:
    """Bin (confidence -> empirical correctness). Returns [(mean_conf, accuracy, count)].

    A calibrated estimator's accuracy rises monotonically with confidence and never has a
    high-confidence bin with low accuracy (an overconfident wrong fix).
    """
    conf = np.asarray(confidences, float)
    cor = np.asarray(correct, bool)
    edges = np.linspace(conf.min(), conf.max() + 1e-9, n_bins + 1)
    out = []
    for i in range(n_bins):
        m = (conf >= edges[i]) & (conf < edges[i + 1])
        if m.any():
            out.append((float(conf[m].mean()), float(cor[m].mean()), int(m.sum())))
    return out


def expected_calibration_error(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 5) -> float:
    """ECE: weighted average |confidence - accuracy| over bins (0 = perfectly calibrated)."""
    curve = reliability_curve(confidences, correct, n_bins=n_bins)
    total = sum(c for _, _, c in curve)
    if total == 0:
        return 0.0
    return float(sum(c * abs(conf - acc) for conf, acc, c in curve) / total)
