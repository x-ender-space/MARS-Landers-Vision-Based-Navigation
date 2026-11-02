"""The real calibration gate: train-synthetic / test-real transfer (companion spec §9).

Synthetic quality is necessary but not sufficient — the acceptance test is that a matcher
trained on synthetic localizes *real* frames within the EDL error budget. This module is the
hook that wires the photometry calibration to that downstream measurement; the heavy run uses
the real matcher + real frames on Spark.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TransferReport:
    median_error_m: float
    p95_error_m: float
    within_budget: bool
    n_frames: int


def evaluate_transfer(
    localization_errors_m: list[float], *, budget_3sigma_m: float
) -> TransferReport:
    """Summarize train-synth/test-real localization errors against the EDL budget."""
    import numpy as np

    e = np.asarray(localization_errors_m, float)
    if e.size == 0:
        return TransferReport(float("nan"), float("nan"), False, 0)
    p95 = float(np.percentile(e, 95))
    # within budget if the 3-sigma proxy (p95-ish) is under the budget
    return TransferReport(
        median_error_m=float(np.median(e)),
        p95_error_m=p95,
        within_budget=bool(p95 <= budget_3sigma_m),
        n_frames=int(e.size),
    )
