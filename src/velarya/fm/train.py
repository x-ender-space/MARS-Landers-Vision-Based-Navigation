"""Device-agnostic FM pretraining loop (MAE + small auxiliary losses).

The same code path runs on laptop (fixtures, a few steps), Spark (ViT-S/B warm-started), and
cloud (full corpus / ViT-L) — only the config (size, backend, device, epochs) differs.
Determinism is enforced via an explicit seed so a run is replayable on the same hardware.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import torch

from velarya.fm.aux_heads import AuxHeads
from velarya.fm.backbone import FMConfig
from velarya.fm.data import FMBatch
from velarya.fm.mae import MarsMAE


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 0.05
    aux_weight: float = 0.1  # small, so aux shapes but does not dominate (TRN §16.8)
    n_mineral_classes: int = 4
    seed: int = 1234


@dataclass
class TrainState:
    step: int = 0
    losses: list[float] = field(default_factory=list)


def set_determinism(seed: int) -> None:
    torch.manual_seed(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:  # pragma: no cover
        pass


def train_fm(
    cfg: FMConfig,
    batches: Iterable[FMBatch],
    tcfg: TrainConfig | None = None,
    *,
    device: str = "cpu",
) -> tuple[MarsMAE, TrainState]:
    """Run MAE+aux pretraining over ``batches``; returns the model + loss trace."""
    tcfg = tcfg or TrainConfig()
    set_determinism(tcfg.seed)

    mae = MarsMAE(cfg).to(device)
    aux = AuxHeads(dim=cfg.dim, n_mineral_classes=tcfg.n_mineral_classes).to(device)
    params = list(mae.parameters()) + list(aux.parameters())
    opt = torch.optim.AdamW(params, lr=tcfg.lr, weight_decay=tcfg.weight_decay)

    state = TrainState()
    mae.train()
    for batch in batches:
        x = batch.x.to(device)
        opt.zero_grad()
        out = mae(x, batch.band_ids.to(device), batch.gsd_m)
        l_ti, l_min = aux.loss(
            out.pooled,
            batch.ti_target.to(device),
            batch.ti_mask.to(device),
            batch.min_target.to(device),
            batch.min_mask.to(device),
        )
        loss = out.loss + tcfg.aux_weight * (l_ti + l_min)
        loss.backward()
        opt.step()
        state.step += 1
        state.losses.append(float(loss.item()))
    return mae, state


def _two_views(x: torch.Tensor, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Two augmented global views for DINO (geometry-safe: flips + light photometric jitter).

    Conservative photometric augmentation given the relighting constraint (Section 7)."""
    def aug(t):
        if torch.rand(1, generator=gen).item() < 0.5:
            t = torch.flip(t, dims=[-1])
        return t + 0.1 * torch.randn(t.shape, generator=gen)

    return aug(x), aug(x)


def train_fm_dino(
    cfg: FMConfig,
    batches: Iterable[FMBatch],
    tcfg: TrainConfig | None = None,
    *,
    device: str = "cpu",
    dino_cfg: dict | None = None,
    teacher_momentum: float = 0.996,
):
    """Run DINOv2 (MIM + self-distillation) pretraining. Returns (MarsDINOv2, TrainState).

    The 2-view path is the cheap DINOv2 config (no maximal multi-crop); warm-start the backbone
    from an MAE checkpoint upstream so this only needs a few epochs (see docs/cloud_estimate.md).
    """
    from velarya.fm.dino import MarsDINOv2

    tcfg = tcfg or TrainConfig()
    set_determinism(tcfg.seed)
    d = dino_cfg or {}
    dino = MarsDINOv2(
        cfg,
        n_prototypes=int(d.get("n_prototypes", 64)),
        mask_ratio=float(d.get("mask_ratio", 0.5)),
        teacher_temp=float(d.get("teacher_temp", 0.04)),
        student_temp=float(d.get("student_temp", 0.1)),
    ).to(device)
    params = list(dino.backbone.parameters()) + list(dino.head.parameters())
    opt = torch.optim.AdamW(params, lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    gen = torch.Generator().manual_seed(tcfg.seed)

    state = TrainState()
    dino.train()
    for batch in batches:
        x = batch.x.to(device)
        v1, v2 = _two_views(x, gen)
        opt.zero_grad()
        out = dino(v1.to(device), v2.to(device), batch.band_ids.to(device), batch.gsd_m)
        out.loss.backward()
        opt.step()
        dino.update_teacher(teacher_momentum)
        state.step += 1
        state.losses.append(float(out.loss.item()))
    return dino, state
