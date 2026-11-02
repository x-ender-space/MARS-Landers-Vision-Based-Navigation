"""End-to-end FM pretraining job — the runnable entrypoint for DGX Spark / cloud H100.

Same code path everywhere; only config differs (size, backend, device, epochs). On Spark it
streams WebDataset shards, warm-starts from an Earth FM, logs to MLflow, checkpoints with
provenance, and writes an EvalReport. On the laptop the same function runs a fixtures smoke
(a few steps) so the orchestration is unit-tested without data or a GPU.

Heavy runs:
    # DGX Spark (ViT-S/B, warm-started)
    velarya pretrain-fm profile=spark fm=vit_b train.shard_glob='${paths.shard_root}/ctx/*.tar'
    # Cloud H100 (full corpus / ViT-L)
    velarya pretrain-fm profile=cloud fm=vit_l train.epochs=100
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from velarya.fm.backbone import FMConfig
from velarya.fm.checkpoint import save_checkpoint
from velarya.fm.data import get_batches
from velarya.fm.eval.reports import EvalReport
from velarya.fm.train import TrainConfig, train_fm
from velarya.fm.warmstart import warm_start

_SIZES: dict[str, Callable[[], FMConfig]] = {
    "nano": FMConfig.nano,
    "vit_s": FMConfig.vit_s,
    "vit_b": FMConfig.vit_b,
    "vit_l": lambda: FMConfig(dim=1024, depth=24, heads=16, patch=16),
}


@dataclass
class PretrainResult:
    checkpoint_path: str
    checkpoint_info: dict
    eval_report: EvalReport
    final_loss: float


def build_fm_config(fm_cfg: dict) -> FMConfig:
    size = str(fm_cfg.get("size", "vit_b"))
    cfg = _SIZES[size]()
    # config overrides that are size-independent
    if "patch" in fm_cfg and size != "nano":
        cfg = FMConfig(
            dim=cfg.dim, depth=cfg.depth, heads=cfg.heads,
            patch=int(fm_cfg["patch"]), max_bands=cfg.max_bands,
            n_register=cfg.n_register, fusion_mode=str(fm_cfg.get("fusion_mode", "attn")),
        )
    return cfg


def pretrain_fm(
    *,
    fm_cfg: dict,
    train_cfg: dict,
    paths: Any,
    profile_name: str,
    device: str = "cpu",
    seed: int = 1234,
    backend: str = "fixtures",
    warm_start_loader: Callable[[], dict] | None = None,
    mlflow_log: bool = False,
) -> PretrainResult:
    """Run the full pretrain job and return the checkpoint + eval report."""
    cfg = build_fm_config(fm_cfg)

    # batches: shards on Spark/cloud, fixtures on laptop / smoke
    if backend == "webdataset":
        batches = get_batches(
            "webdataset",
            shard_glob=str(train_cfg["shard_glob"]),
            batch_size=int(train_cfg.get("batch_size", 64)),
            steps=int(train_cfg.get("steps_per_epoch", 100)),
            seed=seed,
        )
    else:
        batches = get_batches(
            "fixtures",
            n_batches=int(train_cfg.get("steps_per_epoch", 4)),
            batch_size=2,
            bands=2,
            hw=32,
            n_mineral_classes=int(fm_cfg.get("n_mineral_classes", 4)),
            seed=seed,
        )

    tcfg = TrainConfig(
        lr=float(train_cfg.get("lr", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 0.05)),
        aux_weight=float(train_cfg.get("aux_weight", 0.1)),
        n_mineral_classes=int(fm_cfg.get("n_mineral_classes", 4)),
        seed=seed,
    )

    objective = str(fm_cfg.get("objective", "mae"))

    if objective == "dino":
        from velarya.fm.checkpoint import load_backbone_from_checkpoint
        from velarya.fm.train import train_fm_dino

        model, state = train_fm_dino(
            cfg, batches, tcfg, device=device, dino_cfg=fm_cfg.get("dino"),
            teacher_momentum=float((fm_cfg.get("dino") or {}).get("teacher_momentum", 0.996)),
        )
        # the big lever: continue from an already-trained MAE backbone (few epochs needed)
        ws_from = fm_cfg.get("warm_start_from")
        if ws_from and str(ws_from) not in ("null", "none"):
            load_backbone_from_checkpoint(ws_from, model.backbone)
    else:
        model, state = train_fm(cfg, batches, tcfg, device=device)
        # Earth-FM warm start (injected loader; no network in tests)
        if warm_start_loader is not None:
            warm_start(model.backbone, loader=warm_start_loader)

    # checkpoint with provenance
    ckpt_path = Path(paths.checkpoint_root) / f"fm_{objective}_{fm_cfg.get('size', 'vit_b')}.pt"
    info = save_checkpoint(
        ckpt_path,
        model,
        cfg,
        meta={"profile": profile_name, "objective": objective, "steps": state.step, "seed": seed},
    )

    report = EvalReport(
        fm_id=info["checkpoint_hash"][:12],
        recon_psnr=None,
        notes=f"smoke/{objective}/{backend} pretrain, {state.step} steps on {profile_name}",
    )

    if mlflow_log:  # pragma: no cover - Spark/cloud
        _log_mlflow(paths, fm_cfg, tcfg, state, info)

    return PretrainResult(
        checkpoint_path=str(ckpt_path),
        checkpoint_info=info,
        eval_report=report,
        final_loss=state.losses[-1] if state.losses else float("nan"),
    )


def _log_mlflow(paths, fm_cfg, tcfg, state, info) -> None:  # pragma: no cover
    import mlflow

    mlflow.set_tracking_uri(paths.mlflow_uri)
    with mlflow.start_run():
        mlflow.log_params({"fm_size": fm_cfg.get("size"), "lr": tcfg.lr, "seed": tcfg.seed})
        for i, loss in enumerate(state.losses):
            mlflow.log_metric("loss", loss, step=i)
        mlflow.log_dict(info, "checkpoint_info.json")


def resolve_warm_start_loader(name: str | None, device: str = "cpu"):  # pragma: no cover
    """Resolve an Earth-FM warm-start loader by name (Spark/cloud; needs the weights)."""
    if not name or name in ("null", "none"):
        return None

    def loader() -> dict:
        # On Spark/cloud the Earth FM (CLAY/Prithvi/SatMAE) weights are staged locally; load
        # via timm or a local checkpoint path. Kept as an explicit hook, not a hidden download.
        raise NotImplementedError(
            f"stage the '{name}' Earth-FM weights on Spark/cloud and load them here"
        )

    return loader
