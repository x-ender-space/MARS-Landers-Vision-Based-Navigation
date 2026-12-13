"""FM patch tokens as dense alignment channels for Head A v3 (feature-metric pose alignment).

The pose aligner accepts any (C,H,W) feature image. Here the frozen FM's (37,37,1024) patch tokens are
projected onto a k-dim PCA basis (fit on CALIBRATION-fold images only), z-scored per channel, and
bilinearly upsampled to image resolution. Optionally stacked with the hand-made LCN channel, so the FM
supplies appearance-robust structure for the coarse pyramid levels while LCN keeps sub-pixel precision.
An optional learned ``adapter`` (torch module tokens->k) replaces PCA for fine-tuned variants.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import zoom

from velarya.head_a.features import lcn_features


@dataclass
class FMFeatureFn:
    vit: Any  # velarya.fm.dense.FrozenViT (or anything with .dense(img)->(n,n,D))
    mean: np.ndarray  # (D,)
    basis: np.ndarray  # (k,D) rows = principal directions
    scale: np.ndarray  # (k,) per-channel std for z-scoring
    with_lcn: bool = False
    lcn_kw: dict | None = None
    fm_weight: float = 1.0
    adapter: Any = None  # optional callable tokens(n,n,D)->(n,n,k)

    def tokens_to_channels(self, tok: np.ndarray) -> np.ndarray:
        if self.adapter is not None:
            ch = self.adapter(tok)
        else:
            ch = (tok - self.mean) @ self.basis.T
        return ch / self.scale  # (n,n,k)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape
        ch = self.tokens_to_channels(self.vit.dense(img))
        n = ch.shape[0]
        up = np.stack([zoom(ch[..., c], (h / n, w / n), order=1)[:h, :w] for c in range(ch.shape[-1])])
        up = up * self.fm_weight
        if self.with_lcn:
            lf = lcn_features(img, **(self.lcn_kw or {"sigma": 16.0, "pre_blur": 1.0}))
            return np.concatenate([lf, up.astype(lf.dtype)], 0)
        return up


def fit_pca_features(vit, images: list[np.ndarray], k: int = 8, **kw) -> FMFeatureFn:
    """PCA basis of FM tokens over ``images`` (use calibration-fold frames + their renders only)."""
    rows = []
    for im in images:
        t = vit.dense(np.nan_to_num(im, nan=float(np.nanmean(im))))
        rows.append(t.reshape(-1, t.shape[-1]))
    X = np.concatenate(rows, 0).astype(np.float64)
    mu = X.mean(0)
    Xc = X - mu
    # top-k right singular vectors via the (D,D) covariance (D=1024, cheap)
    cov = Xc.T @ Xc / max(len(Xc) - 1, 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1][:k]
    basis = evecs[:, order].T
    scale = np.sqrt(np.maximum(evals[order], 1e-12))
    return FMFeatureFn(vit, mu.astype(np.float32), basis.astype(np.float32), scale.astype(np.float32), **kw)
