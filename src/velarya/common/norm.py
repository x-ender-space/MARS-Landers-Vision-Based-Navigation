"""Per-band normalization (robust), stored in the manifest for reproducible inference.

Plan §H / TRN §16.4: bands span panchromatic optical and DTM-derived geometric channels
whose ranges differ by orders of magnitude. Use robust per-band standardization (median +
MAD, or 2nd/98th-percentile clip then z-score), computed once over the corpus and *frozen*
so normalization is bit-identical at train and inference. Min-max is avoided (outlier-
sensitive on Mars albedo extremes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_MAD_TO_STD = 1.4826  # MAD -> std for a normal distribution


@dataclass(frozen=True)
class BandStats:
    """Frozen robust statistics for one band."""

    median: float
    mad: float
    p2: float
    p98: float

    def to_dict(self) -> dict:
        return {"median": self.median, "mad": self.mad, "p2": self.p2, "p98": self.p98}

    @classmethod
    def from_dict(cls, d: dict) -> BandStats:
        return cls(median=d["median"], mad=d["mad"], p2=d["p2"], p98=d["p98"])


def compute_band_stats(values: np.ndarray) -> BandStats:
    """Compute robust stats over one band's valid (non-NaN) pixels."""
    v = values[np.isfinite(values)].astype(np.float64)
    if v.size == 0:
        return BandStats(0.0, 1.0, 0.0, 1.0)
    median = float(np.median(v))
    mad = float(np.median(np.abs(v - median)))
    p2, p98 = (float(x) for x in np.percentile(v, [2, 98]))
    return BandStats(median=median, mad=mad, p2=p2, p98=p98)


def normalize(arr: np.ndarray, stats: BandStats, *, method: str = "mad") -> np.ndarray:
    """Normalize one band with frozen stats.

    ``mad``: robust z-score (median / MAD). ``clip_z``: 2/98 clip then z-score over the clip.
    NaNs are preserved (masked downstream; never a learnable value).
    """
    out = arr.astype(np.float32, copy=True)
    if method == "mad":
        scale = stats.mad * _MAD_TO_STD
        scale = scale if scale > 1e-8 else 1.0
        return (out - stats.median) / scale
    if method == "clip_z":
        lo, hi = stats.p2, stats.p98
        rng = (hi - lo) if (hi - lo) > 1e-8 else 1.0
        return np.clip((out - lo) / rng, 0.0, 1.0) * 2.0 - 1.0
    raise ValueError(f"unknown normalization method: {method!r}")
