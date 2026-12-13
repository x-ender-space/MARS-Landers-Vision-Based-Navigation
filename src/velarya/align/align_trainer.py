"""Stage-2 trainer: train the descent encoder into the frozen FM space.

The FM is frozen (design principle #2): this trainer asserts no FM gradient flows. It pairs a
descent frame with its matching orbital tile embedding (positive) and mined hard negatives,
and minimizes InfoNCE.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from velarya.align.contrastive import info_nce
from velarya.align.descent_encoder import DescentEncoder
from velarya.fm.encoder_api import FMEncoder


@dataclass
class AlignState:
    step: int = 0
    losses: list[float] = field(default_factory=list)


def assert_fm_frozen(fm: FMEncoder) -> None:
    if any(p.requires_grad for p in fm.parameters()):
        raise AssertionError("FM must be frozen during stage-2 alignment")


class Stage2Trainer:
    def __init__(self, fm: FMEncoder, descent: DescentEncoder, *, lr: float = 1e-3, temp: float = 0.07):
        fm.freeze()
        assert_fm_frozen(fm)
        self.fm = fm
        self.descent = descent
        self.temp = temp
        self.opt = torch.optim.AdamW(descent.parameters(), lr=lr)

    def step(
        self,
        frame: torch.Tensor,
        gsd_m: float,
        altitude_m: float,
        positive_tile: torch.Tensor,
        positive_band_ids: torch.Tensor,
        negative_pooled: torch.Tensor,
    ) -> float:
        with torch.no_grad():
            pos = self.fm(positive_tile, positive_band_ids, gsd_m).pooled  # frozen target
        self.opt.zero_grad()
        emb = self.descent(frame, gsd_m=gsd_m, altitude_m=altitude_m)
        loss = info_nce(emb.pooled, pos, negative_pooled.unsqueeze(0), temperature=self.temp)
        loss.backward()
        # the FM must not have accumulated gradients
        assert all(p.grad is None for p in self.fm.parameters())
        self.opt.step()
        return float(loss.item())
