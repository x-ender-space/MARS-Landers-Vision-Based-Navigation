"""Frozen ViT-L feature extractors (CLAY teacher / Mars FM RC) for nav-head features and the FM ablation.

Two uses in v2:
  * ``dense(img)`` -> (37,37,1024) patch tokens — the v2 Head A feature lock (CLAY: sharper for the lock).
  * ``embed(img)`` -> (1024,) global descriptor (mean patch token) — the coarse-search score in the P5
    with/without-FM ablation (Mars FM RC: the descent-adapted retrieval specialist).
DGX only (timm + checkpoint files); lazy imports keep the laptop suite light.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

CLAY_CKPT = "/home/space1/clay-data/clay/v1.5/clay-v1.5.ckpt"
RC_CKPT = "/mnt/mars-trn/checkpoints/fm_mars_dinov2_descent_step1500_RC.pt"
PRE = 5  # CLS + 4 register tokens


@dataclass
class FrozenViT:
    model: Any
    device: str
    img: int = 518
    name: str = "vit"

    @classmethod
    def load(cls, which: str = "clay", device: str | None = None) -> FrozenViT:
        import timm
        import torch

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        m = timm.create_model("vit_large_patch14_reg4_dinov2", pretrained=False, img_size=518, in_chans=3,
                              num_classes=0, dynamic_img_size=True)
        if which == "clay":
            ck = torch.load(CLAY_CKPT, map_location="cpu", weights_only=False)
            sd = {k[14:]: v for k, v in ck["state_dict"].items() if k.startswith("model.teacher.")}
        elif which == "rc":
            ck = torch.load(RC_CKPT, map_location="cpu", weights_only=False)
            sd = {k[2:]: v for k, v in ck["model"].items() if k.startswith("t.")}
        else:
            raise ValueError(which)
        m.load_state_dict(sd, strict=False)
        return cls(m.to(dev).eval(), dev, name=which)

    def _tokens(self, img: np.ndarray) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        a = np.nan_to_num(np.asarray(img, np.float32), nan=float(np.nanmean(img)))
        lo, hi = np.percentile(a, [1, 99])
        a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
        t = torch.from_numpy(a)[None, None]
        t = F.interpolate(t, self.img, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1).to(self.device)
        with torch.no_grad(), torch.autocast(self.device if self.device == "cuda" else "cpu", dtype=torch.bfloat16,
                                             enabled=self.device == "cuda"):
            fe = self.model.forward_features(t)
        return fe[0, PRE:, :].float().cpu().numpy()

    def dense(self, img: np.ndarray) -> np.ndarray:
        p = self._tokens(img)
        n = int(round(p.shape[0] ** 0.5))
        return p.reshape(n, n, -1)

    def embed(self, img: np.ndarray) -> np.ndarray:
        return self._tokens(img).mean(0)

    @property
    def stride_px(self) -> float:
        return self.img / 37.0
