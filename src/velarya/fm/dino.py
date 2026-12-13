"""MarsDINOv2 — masked image modeling + self-distillation (TRN §16.1).

The production FM objective: strong frozen features for BOTH retrieval and dense heads from one
backbone. This is a compact, faithful implementation on the shared MarsViT backbone:

- DINO: a momentum (EMA) teacher; the student matches the teacher's centered+sharpened output
  distribution over learned prototypes, across two augmented views (self-distillation).
- iBOT: masked-image modeling by distillation — the student predicts the teacher's per-patch
  distribution at masked positions.

Same ``.backbone`` interface as MarsMAE, so ``FMEncoder.from_dino`` consumes it identically.
Migration MAE -> DINOv2 is gated by the FM eval (frozen-kNN recall, §16.12).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from velarya.fm.aggregation import GeM
from velarya.fm.backbone import FMConfig, MarsViT


class DINOHead(nn.Module):
    """Projection to prototype logits (MLP + normalized last layer)."""

    def __init__(self, dim: int, n_prototypes: int = 64, hidden: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.last = nn.Linear(hidden, n_prototypes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.normalize(self.mlp(x), dim=-1)
        return self.last(h)


@dataclass
class DINOOutput:
    loss: torch.Tensor
    dino_loss: torch.Tensor
    ibot_loss: torch.Tensor


class MarsDINOv2(nn.Module):
    def __init__(
        self,
        cfg: FMConfig,
        *,
        n_prototypes: int = 64,
        mask_ratio: float = 0.5,
        teacher_temp: float = 0.04,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
    ):
        super().__init__()
        self.cfg = cfg
        self.mask_ratio = mask_ratio
        self.teacher_temp = teacher_temp
        self.student_temp = student_temp
        self.center_momentum = center_momentum

        self.backbone = MarsViT(cfg)  # student (this is the FM after training)
        self.head = DINOHead(cfg.dim, n_prototypes)
        self.teacher_backbone = MarsViT(cfg)
        self.teacher_head = DINOHead(cfg.dim, n_prototypes)
        self.pool = GeM()
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.dim))
        nn.init.normal_(self.mask_token, std=0.02)

        self._sync_teacher(1.0)  # teacher starts == student
        for p in list(self.teacher_backbone.parameters()) + list(self.teacher_head.parameters()):
            p.requires_grad_(False)
        self.register_buffer("center", torch.zeros(1, n_prototypes))
        self.register_buffer("patch_center", torch.zeros(1, n_prototypes))

    # --- teacher EMA -------------------------------------------------------------
    @torch.no_grad()
    def _sync_teacher(self, m: float) -> None:
        for ts, ss in ((self.teacher_backbone, self.backbone), (self.teacher_head, self.head)):
            for tp, sp in zip(ts.parameters(), ss.parameters(), strict=True):
                tp.mul_(m).add_(sp.detach(), alpha=1 - m)

    @torch.no_grad()
    def update_teacher(self, momentum: float = 0.99) -> None:
        self._sync_teacher(momentum)

    # --- helpers -----------------------------------------------------------------
    def _mask_tokens(self, tok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, d = tok.shape
        n_mask = max(1, int(n * self.mask_ratio))
        idx = torch.rand(b, n, device=tok.device).argsort(1)[:, :n_mask]
        masked = tok.clone()
        masked.scatter_(1, idx[..., None].expand(-1, -1, d), self.mask_token.expand(b, n_mask, d))
        return masked, idx

    def _dino_ce(self, student_logits, teacher_logits, center) -> torch.Tensor:
        t = F.softmax((teacher_logits - center) / self.teacher_temp, dim=-1).detach()
        s = F.log_softmax(student_logits / self.student_temp, dim=-1)
        return -(t * s).sum(-1).mean()

    # --- forward -----------------------------------------------------------------
    def forward(self, view1: torch.Tensor, view2: torch.Tensor, band_ids, gsd_m: float) -> DINOOutput:
        # DINO: student(view1) matches teacher(view2) and vice-versa on the pooled feature
        s1 = self.head(self.pool(self.backbone(view1, band_ids, gsd_m).dense_tokens))
        s2 = self.head(self.pool(self.backbone(view2, band_ids, gsd_m).dense_tokens))
        with torch.no_grad():
            t1 = self.teacher_head(self.pool(self.teacher_backbone(view1, band_ids, gsd_m).dense_tokens))
            t2 = self.teacher_head(self.pool(self.teacher_backbone(view2, band_ids, gsd_m).dense_tokens))
        dino_loss = 0.5 * (self._dino_ce(s1, t2, self.center) + self._dino_ce(s2, t1, self.center))

        # iBOT: masked student patches predict teacher patch distribution at those positions
        tok = self.backbone.tokenize(view1, band_ids, gsd_m)
        masked, idx = self._mask_tokens(tok)
        r = self.cfg.n_register
        s_dense = self.backbone.encode_with_registers(masked)[:, r:]
        with torch.no_grad():
            t_dense = self.teacher_backbone(view1, band_ids, gsd_m).dense_tokens
        d = s_dense.shape[-1]
        s_masked = torch.gather(s_dense, 1, idx[..., None].expand(-1, -1, d))
        t_masked = torch.gather(t_dense, 1, idx[..., None].expand(-1, -1, d))
        s_logits = self.head(s_masked)
        t_logits = self.teacher_head(t_masked)
        ibot_loss = self._dino_ce(
            s_logits.reshape(-1, s_logits.shape[-1]),
            t_logits.reshape(-1, t_logits.shape[-1]),
            self.patch_center,
        )

        self._update_centers(torch.cat([t1, t2]), t_logits.reshape(-1, t_logits.shape[-1]))
        return DINOOutput(loss=dino_loss + ibot_loss, dino_loss=dino_loss, ibot_loss=ibot_loss)

    @torch.no_grad()
    def _update_centers(self, teacher_view_logits, teacher_patch_logits) -> None:
        m = self.center_momentum
        self.center.mul_(m).add_(teacher_view_logits.mean(0, keepdim=True), alpha=1 - m)
        self.patch_center.mul_(m).add_(teacher_patch_logits.mean(0, keepdim=True), alpha=1 - m)
