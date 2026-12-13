"""MarsMAE — masked-autoencoder pretraining objective (TRN §16.9).

The baseline FM objective: mask 75% of patch tokens, encode the visible 25% with the shared
MarsViT encoder (so the trained encoder *is* the FM), then a lightweight decoder reconstructs
the masked patches. Loss is MSE on masked patches with per-patch-normalized targets, summed
across bands, plus the small auxiliary losses (AuxHeads). DINOv2/iBOT is a later gated upgrade
that swaps this objective for the same backbone.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from velarya.fm.aggregation import GeM
from velarya.fm.backbone import FMConfig, MarsViT


@dataclass
class MAEOutput:
    loss: torch.Tensor
    recon_loss: torch.Tensor
    pooled: torch.Tensor  # GeM-pooled encoder feature (for aux heads / probing)


class MarsMAE(nn.Module):
    def __init__(
        self,
        cfg: FMConfig,
        *,
        mask_ratio: float = 0.75,
        dec_dim: int = 128,
        dec_depth: int = 2,
    ):
        super().__init__()
        self.cfg = cfg
        self.mask_ratio = mask_ratio
        self.backbone = MarsViT(cfg)
        self.pool = GeM()
        self.to_dec = nn.Linear(cfg.dim, dec_dim)
        self.mask_tok = nn.Parameter(torch.zeros(1, 1, dec_dim))
        layer = nn.TransformerEncoderLayer(
            dec_dim, max(2, dec_dim // 16), dim_feedforward=dec_dim * 2, batch_first=True
        )
        self.decoder = nn.TransformerEncoder(layer, dec_depth)
        self.recon = nn.Linear(dec_dim, cfg.patch * cfg.patch)
        nn.init.normal_(self.mask_tok, std=0.02)

    def _mask(self, n: int, b: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        keep = max(1, int(n * (1 - self.mask_ratio)))
        idx = torch.rand(b, n, device=device).argsort(1)
        return idx[:, :keep], idx[:, keep:]

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        """(B,C,H,W) -> (B, N, C*patch*patch) per-band-normalized targets."""
        p = self.cfg.patch
        b, c, h, w = x.shape
        nh, nw = h // p, w // p
        xp = x.reshape(b, c, nh, p, nw, p).permute(0, 2, 4, 1, 3, 5)
        xp = xp.reshape(b, nh * nw, c, p * p)
        mean = xp.mean(dim=-1, keepdim=True)
        std = xp.std(dim=-1, keepdim=True) + 1e-6
        xp = (xp - mean) / std
        return xp.reshape(b, nh * nw, c * p * p)

    def forward(
        self, x: torch.Tensor, band_ids: torch.Tensor, gsd_m: float
    ) -> MAEOutput:
        tok = self.backbone.tokenize(x, band_ids, gsd_m)  # (B,N,D)
        b, n, d = tok.shape
        keep_idx, mask_idx = self._mask(n, b, tok.device)
        vis = torch.gather(tok, 1, keep_idx[..., None].expand(-1, -1, d))

        enc = self.backbone.encode_with_registers(vis)  # (B, R+keep, D)
        r = self.cfg.n_register
        pooled = self.pool(enc[:, r:])  # for aux / probe
        enc_vis = self.to_dec(enc[:, r:])  # (B, keep, dec)

        # scatter visible tokens back, fill masked slots with the mask token.
        # Match the mask-token dtype to the encoder output so mixed-precision (autocast bf16)
        # scatter_ doesn't fail on a fp32-vs-bf16 dtype mismatch.
        dec_dim = enc_vis.shape[-1]
        full = self.mask_tok.to(enc_vis.dtype).expand(b, n, -1).clone()
        full.scatter_(1, keep_idx[..., None].expand(-1, -1, dec_dim), enc_vis)
        dec = self.decoder(full)
        pred = self.recon(dec)  # (B,N,patch*patch) -- per-band averaged target below

        target = self._patchify(x)  # (B,N,C*p*p)
        c = x.shape[1]
        p2 = self.cfg.patch * self.cfg.patch
        target = target.reshape(b, n, c, p2).mean(2)  # average bands -> (B,N,p*p)

        masked = torch.zeros(b, n, device=x.device, dtype=torch.bool)
        masked.scatter_(1, mask_idx, True)
        diff = ((pred - target) ** 2).mean(-1)  # (B,N)
        recon_loss = (diff * masked).sum() / masked.sum().clamp(min=1)
        return MAEOutput(loss=recon_loss, recon_loss=recon_loss, pooled=pooled)
