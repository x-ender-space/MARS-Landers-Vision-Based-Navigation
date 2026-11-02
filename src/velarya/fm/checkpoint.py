"""FM checkpoint save/load with content-addressed provenance.

A checkpoint bundles the model weights, the FMConfig, the frozen normalization policy, the
training config, and a content hash so it can be referenced from the signed release manifest.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch

from velarya.fm.backbone import FMConfig
from velarya.provenance.hashing import hash_file, hash_json_obj


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    cfg: FMConfig,
    *,
    meta: dict | None = None,
) -> dict:
    """Write ``<path>`` (weights) + ``<path>.meta.json``; return the meta with hashes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    info = {
        "fm_config": asdict(cfg),
        "weights_hash": hash_file(path),
        "meta": meta or {},
    }
    info["checkpoint_hash"] = hash_json_obj(info)
    Path(str(path) + ".meta.json").write_text(json.dumps(info, indent=2, sort_keys=True))
    return info


def load_backbone_from_checkpoint(path: str | Path, target_backbone: torch.nn.Module) -> int:
    """Load the ``backbone.*`` weights from an MAE/DINO checkpoint into ``target_backbone``.

    Used by ``warm_start_from``: DINOv2 continues from an already-trained MAE backbone, so it
    only needs a few epochs. Returns the number of tensors transferred.
    """
    sd = torch.load(Path(path), map_location="cpu")
    prefix = "backbone."
    sub = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    tgt = target_backbone.state_dict()
    loadable = {k: v for k, v in sub.items() if k in tgt and tuple(v.shape) == tuple(tgt[k].shape)}
    target_backbone.load_state_dict(loadable, strict=False)
    return len(loadable)


def load_checkpoint(path: str | Path, model: torch.nn.Module) -> dict:
    """Load weights into ``model``; verify the recorded weights hash; return the meta."""
    path = Path(path)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    meta_path = Path(str(path) + ".meta.json")
    if not meta_path.exists():
        return {}
    info = json.loads(meta_path.read_text())
    recorded = info.get("weights_hash")
    if recorded is not None and recorded != hash_file(path):
        raise ValueError(f"checkpoint weights hash mismatch for {path}")
    return info
