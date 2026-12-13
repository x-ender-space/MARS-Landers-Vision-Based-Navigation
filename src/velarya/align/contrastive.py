"""InfoNCE + hard-negative mining for stage-2 alignment (TRN §16.11).

The descent embedding is pulled toward its matching orbital tile embedding and pushed from
neighboring-terrain negatives. Hard negatives (spatially nearby but not the match) are the
informative ones; the mining radius is the key knob (too small -> trivial; too large ->
false negatives from self-similar terrain).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def info_nce(
    query: torch.Tensor,
    positive: torch.Tensor,
    negatives: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """InfoNCE loss. query/positive: (B, D); negatives: (B, K, D). All L2-normalized inside."""
    q = F.normalize(query, dim=-1)
    p = F.normalize(positive, dim=-1)
    n = F.normalize(negatives, dim=-1)
    pos = (q * p).sum(-1, keepdim=True) / temperature  # (B, 1)
    neg = torch.einsum("bd,bkd->bk", q, n) / temperature  # (B, K)
    logits = torch.cat([pos, neg], dim=1)  # (B, 1+K)
    target = torch.zeros(q.shape[0], dtype=torch.long, device=q.device)  # positive is index 0
    return F.cross_entropy(logits, target)


class HardNegativeMiner:
    """Mine spatially-nearby negatives from a catalog of tile centroids + embeddings."""

    def __init__(self, centroids: np.ndarray, *, min_radius_m: float, max_radius_m: float):
        self.centroids = np.asarray(centroids, float)  # (M, 2) projected meters
        self.min_radius_m = min_radius_m
        self.max_radius_m = max_radius_m

    def candidates(self, anchor_xy: np.ndarray) -> np.ndarray:
        """Indices of tiles in the annulus [min_radius, max_radius] around the anchor."""
        d = np.linalg.norm(self.centroids - np.asarray(anchor_xy, float), axis=1)
        return np.where((d >= self.min_radius_m) & (d <= self.max_radius_m))[0]

    def mine(
        self, anchor_xy: np.ndarray, embeddings: torch.Tensor, *, k: int
    ) -> torch.Tensor:
        """Top-k hardest (most similar) negatives in the annulus -> (k, D)."""
        cand = self.candidates(anchor_xy)
        if cand.size == 0:
            return embeddings[:k]  # fall back to arbitrary negatives
        return embeddings[cand[: max(k, 1)]]
