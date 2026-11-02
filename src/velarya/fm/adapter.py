"""Lightweight heads fine-tuned on top of the frozen Mars FM (RC) for the two navigation jobs.

* ``DenseAdapter``   — tokens (n,n,1024) -> k alignment channels for the v3 pose solver, trained with a
  dense InfoNCE correspondence loss between a relit/degraded "descent-like" render and the ortho render
  of the same pose (token (i,j) ↔ token (i,j); spatial neighbours excluded from the negatives).
* ``RetrievalHead``  — GeM-pooled tokens -> 256-d L2-normalised global descriptor for km-scale
  acquisition, trained with InfoNCE where the other tiles of the batch (including spatial neighbours)
  are the negatives.
The backbone stays frozen: cheap to train, cannot destroy what the FM already encodes, and the heads add
<1 % compute. Training never sees a real descent frame (see scripts/v2/train_fm_adapter.py).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseAdapter(nn.Module):
    def __init__(self, d_in: int = 1024, k: int = 8, hidden: int = 256):
        super().__init__()
        self.k = k
        self.net = nn.Sequential(nn.Conv2d(d_in, hidden, 1), nn.GELU(), nn.Conv2d(hidden, hidden, 3, padding=1),
                                 nn.GELU(), nn.Conv2d(hidden, k, 1))

    def forward(self, tok: torch.Tensor) -> torch.Tensor:  # (B,n,n,D) -> (B,k,n,n)
        return self.net(tok.permute(0, 3, 1, 2))


class RetrievalHead(nn.Module):
    def __init__(self, d_in: int = 1024, d_out: int = 256, p: float = 3.0):
        super().__init__()
        self.register_buffer("p", torch.tensor(p))
        self.proj = nn.Sequential(nn.Linear(d_in, 512), nn.GELU(), nn.Linear(512, d_out))

    def forward(self, tok: torch.Tensor) -> torch.Tensor:  # (B,N,D) tokens or (B,D) pre-pooled -> (B,d_out)
        g = gem(tok, float(self.p)) if tok.dim() == 3 else tok
        return F.normalize(self.proj(g), dim=-1)


def gem(tok: torch.Tensor, p: float = 3.0) -> torch.Tensor:
    """Signed generalised-mean pooling over tokens (B,N,D)->(B,D); p fixed so pools can be precomputed."""
    return (tok.abs().clamp(min=1e-6) ** p).mean(1) ** (1.0 / p) * torch.sign(tok.mean(1))


def dense_infonce(a: torch.Tensor, b: torch.Tensor, tau: float = 0.07, excl: int = 1) -> torch.Tensor:
    """a,b: (B,k,n,n). Per image: token i of a must match token i of b among all tokens of b,
    excluding the (2*excl+1)^2 spatial neighbourhood (near-duplicates) from the negatives."""
    B, k, n, _ = a.shape
    a = F.normalize(a.flatten(2), dim=1)  # (B,k,N)
    b = F.normalize(b.flatten(2), dim=1)
    logits = torch.einsum("bki,bkj->bij", a, b) / tau  # (B,N,N)
    ii, jj = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    pos = torch.stack([ii.flatten(), jj.flatten()], 1).to(a.device)
    d = (pos[:, None, :] - pos[None, :, :]).abs().amax(-1)  # Chebyshev distance (N,N)
    mask = (d <= excl) & (d > 0)
    logits = logits.masked_fill(mask[None], float("-inf"))
    tgt = torch.arange(n * n, device=a.device).expand(B, -1)
    return F.cross_entropy(logits.reshape(-1, n * n), tgt.reshape(-1))


def global_infonce(q: torch.Tensor, k: torch.Tensor, tau: float = 0.05) -> torch.Tensor:
    logits = q @ k.T / tau
    t = torch.arange(len(q), device=q.device)
    return 0.5 * (F.cross_entropy(logits, t) + F.cross_entropy(logits.T, t))


class _NumpyWrap:
    def __init__(self, mod: nn.Module, device: str, kind: str, token_mean: torch.Tensor | None = None):
        self.mod = mod.to(device).eval()
        self.device = device
        self.kind = kind
        self.k = getattr(mod, "k", None)
        self.mu = None if token_mean is None else token_mean.to(device)

    @torch.no_grad()
    def __call__(self, tok: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(np.ascontiguousarray(tok, dtype=np.float32))[None].to(self.device)
        if self.kind == "dense":  # (n,n,D) -> (n,n,k); centred exactly as in training
            if self.mu is not None:
                t = t - self.mu
            return self.mod(t)[0].permute(1, 2, 0).float().cpu().numpy()
        return self.mod(t)[0].float().cpu().numpy()  # (N,D) -> (d,)


def load_adapter(path: str, device: str = "cpu") -> _NumpyWrap:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = DenseAdapter(**ck["dense_cfg"])
    m.load_state_dict(ck["dense"])
    return _NumpyWrap(m, device, "dense", ck.get("token_mean"))


def load_retrieval_head(path: str, device: str = "cpu") -> _NumpyWrap:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = RetrievalHead(**ck["retr_cfg"])
    m.load_state_dict(ck["retr"])
    return _NumpyWrap(m, device, "retr")
