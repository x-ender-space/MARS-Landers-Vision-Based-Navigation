"""Knowledge distillation: frozen teacher -> small student (TRN §16.14).

Feature distillation (match the teacher's pooled embedding) for the descent encoder; a logit
variant applies for the crater head. The teacher is frozen; only the student trains.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DistillResult:
    losses: list[float] = field(default_factory=list)

    @property
    def improved(self) -> bool:
        return len(self.losses) >= 2 and self.losses[-1] < self.losses[0]


class Distiller:
    """Train ``student`` to match ``teacher_fn`` outputs on provided batches."""

    def __init__(
        self,
        student: nn.Module,
        teacher_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        lr: float = 1e-3,
    ):
        self.student = student
        self.teacher_fn = teacher_fn  # frozen teacher (no grad inside)
        self.opt = torch.optim.Adam(student.parameters(), lr=lr)

    def step(self, x: torch.Tensor) -> float:
        with torch.no_grad():
            target = self.teacher_fn(x)
        self.opt.zero_grad()
        pred = self.student(x)
        loss = F.mse_loss(pred, target)
        loss.backward()
        self.opt.step()
        return float(loss.item())

    def fit(self, batches: list[torch.Tensor]) -> DistillResult:
        res = DistillResult()
        self.student.train()
        for x in batches:
            res.losses.append(self.step(x))
        return res
