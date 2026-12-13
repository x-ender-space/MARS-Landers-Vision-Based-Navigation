"""Pooled-embedding heads for coarse retrieval / rover relocalization (TRN §16.10).

A single global vector is coarse-only; the precision fix uses dense tokens directly. Start
with GeM (light), upgrade to NetVLAD if retrieval recall plateaus. Both map (B,N,D)->(B,D')
and L2-normalize.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeM(nn.Module):
    """Generalized-mean pooling with a learnable exponent p."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p)))
        self.eps = eps

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:  # (B,N,D)->(B,D)
        x = tokens.clamp(min=self.eps).pow(self.p).mean(1).pow(1.0 / self.p)
        return F.normalize(x, dim=-1)


class NetVLAD(nn.Module):
    """Cluster-residual aggregation (strong for place recognition)."""

    def __init__(self, num_clusters: int = 16, dim: int = 768):
        super().__init__()
        self.num_clusters = num_clusters
        self.dim = dim
        self.centroids = nn.Parameter(torch.randn(num_clusters, dim) * 0.01)
        self.assign = nn.Linear(dim, num_clusters)  # soft assignment

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:  # (B,N,D)->(B,K*D)
        b, n, d = tokens.shape
        soft = F.softmax(self.assign(tokens), dim=-1)  # (B,N,K)
        # residuals: tokens - centroid, weighted by soft assignment, summed over N
        x = tokens.unsqueeze(2)  # (B,N,1,D)
        c = self.centroids.view(1, 1, self.num_clusters, d)  # (1,1,K,D)
        residual = (x - c) * soft.unsqueeze(-1)  # (B,N,K,D)
        vlad = residual.sum(dim=1)  # (B,K,D)
        vlad = F.normalize(vlad, dim=-1)  # intra-norm
        out = vlad.reshape(b, self.num_clusters * d)
        return F.normalize(out, dim=-1)
