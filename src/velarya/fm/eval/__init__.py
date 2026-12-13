"""FM evaluation — validate the backbone independent of nav (TRN §16.12).

Frozen-kNN retrieval recall is the primary FM metric and the gate for the MAE->DINOv2
upgrade. Splits are geographic-holdout (never random-tile) to avoid near-duplicate leakage.
"""

from velarya.fm.eval.linear_probe import linear_probe_accuracy
from velarya.fm.eval.reports import EvalReport
from velarya.fm.eval.retrieval import frozen_knn_recall, recall_at_k

__all__ = [
    "frozen_knn_recall",
    "recall_at_k",
    "linear_probe_accuracy",
    "EvalReport",
]
