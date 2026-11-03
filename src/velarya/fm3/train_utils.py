"""Shared preprocessing for FM v3 training and inference."""

import numpy as np


def norm_img(a: np.ndarray) -> np.ndarray:
    """Per-image robust standardisation for the fine CNN branch (same at train and inference)."""
    a = np.nan_to_num(np.asarray(a, np.float32))
    lo, hi = np.percentile(a, [1, 99])
    return ((np.clip(a, lo, hi) - (lo + hi) / 2) / max(hi - lo, 1e-6) * 2).astype(np.float32)
