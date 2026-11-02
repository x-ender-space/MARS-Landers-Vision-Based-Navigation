"""Serializable FM evaluation report (feeds the release bundle + upgrade decision)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class EvalReport:
    fm_id: str
    recall_at_k: dict[int, float] = field(default_factory=dict)
    linear_probe_acc: dict[str, float] = field(default_factory=dict)
    recon_psnr: float | None = None
    notes: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=2)

    @classmethod
    def from_json(cls, s: str) -> EvalReport:
        d = json.loads(s)
        d["recall_at_k"] = {int(k): v for k, v in d.get("recall_at_k", {}).items()}
        return cls(**d)

    def meets_upgrade_gate(self, *, min_recall_at_5: float) -> bool:
        """Whether retrieval recall justifies staying on MAE vs migrating to DINOv2."""
        return self.recall_at_k.get(5, 0.0) >= min_recall_at_5
