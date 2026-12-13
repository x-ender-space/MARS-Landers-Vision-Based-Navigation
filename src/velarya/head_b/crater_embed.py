"""Local-constellation crater descriptors (TRN §3 step 6).

A single crater is ambiguous; its *local arrangement* is discriminative. For each crater we
build a descriptor from its k nearest neighbors that is invariant to translation, rotation,
and scale: the sorted neighbor distances normalized by their mean (scale + rotation
invariant), concatenated with the sorted adjacent angular gaps (rotation invariant). This
disambiguates near-identical single craters in dense fields like Jezero.
"""

from __future__ import annotations

import numpy as np


def _knn(points: np.ndarray, i: int, k: int) -> np.ndarray:
    d = np.linalg.norm(points - points[i], axis=1)
    order = np.argsort(d)
    return order[1 : k + 1]  # exclude self


def constellation_descriptor(points: np.ndarray, i: int, k: int = 6) -> np.ndarray:
    """Descriptor for crater ``i`` from its k nearest neighbors (invariant)."""
    if len(points) <= 1:
        return np.zeros(2 * k)
    nn = _knn(points, i, min(k, len(points) - 1))
    rel = points[nn] - points[i]
    dist = np.linalg.norm(rel, axis=1)
    dist_norm = dist / (dist.mean() + 1e-9)  # scale invariant
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    ang_sorted = np.sort(ang)
    gaps = np.diff(np.concatenate([ang_sorted, ang_sorted[:1] + 2 * np.pi]))  # rotation inv.
    feat = np.concatenate([np.sort(dist_norm), np.sort(gaps)])
    # pad/truncate to fixed length 2k
    out = np.zeros(2 * k)
    out[: min(len(feat), 2 * k)] = feat[: 2 * k]
    return out


def constellation_descriptors(points: np.ndarray, k: int = 6) -> np.ndarray:
    """(M, 2k) descriptors for all craters given their (M, 2) coordinates."""
    points = np.asarray(points, float)
    return np.stack([constellation_descriptor(points, i, k) for i in range(len(points))])
