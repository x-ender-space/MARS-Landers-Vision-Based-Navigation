"""Calibration loop — fit the renderer to real frames (companion spec §9).

Render the same locations/poses as real MARDI/LCAM frames, fit tau/airlight/BRDF/noise by
minimizing the synthetic-vs-real gap, and gate on "statistically indistinguishable" (domain
classifier AUC -> 0.5) plus the real test: train-synth / test-real localization within the EDL
budget. Each landing tightens the renderer for all future sites (the flywheel).
"""

from velarya.synth.calibration.fit import fit_atmosphere
from velarya.synth.calibration.metrics import (
    domain_classifier_auc,
    edge_density,
    gap_metric,
    histogram_distance,
    psd_distance,
)

__all__ = [
    "fit_atmosphere",
    "domain_classifier_auc",
    "edge_density",
    "gap_metric",
    "histogram_distance",
    "psd_distance",
]
