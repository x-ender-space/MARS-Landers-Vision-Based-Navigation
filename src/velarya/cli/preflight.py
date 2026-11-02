"""Config preflight — catch expensive misconfigurations before they hit DGX/cloud.

Pure validation over the resolved config + runtime capabilities; returns findings at three
severities. ``fail`` should block a launch (it would waste GPU time or produce nothing);
``warn`` is a likely mistake; ``info`` is an action reminder. Laptop-testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Severity = Literal["fail", "warn", "info"]


@dataclass
class Finding:
    severity: Severity
    message: str


def preflight_findings(
    *,
    profile_name: str,
    capabilities: dict,
    fm_cfg: dict,
    train_cfg: dict,
    cuda_available: bool,
) -> list[Finding]:
    f: list[Finding] = []
    caps = capabilities
    size = str(fm_cfg.get("size", "vit_b"))
    shard_glob = train_cfg.get("shard_glob")
    allow_train = bool(caps.get("allow_train"))
    full_corpus = bool(caps.get("full_corpus"))

    # device sanity
    if allow_train and not cuda_available and profile_name != "laptop":
        f.append(Finding("warn", f"profile '{profile_name}' expects a GPU but CUDA is unavailable here"))

    # training needs data (beyond the fixtures smoke)
    if allow_train and profile_name in ("spark", "cloud") and not shard_glob:
        f.append(Finding("fail", "training on spark/cloud needs train.shard_glob (no shards = nothing to train on)"))

    # model size vs machine
    if size in ("vit_l",) and profile_name == "spark":
        f.append(Finding("warn", "ViT-L on Spark is multi-week wall-clock; run it on cloud (profile=cloud)"))
    if full_corpus and size == "nano":
        f.append(Finding("warn", "full_corpus run with a 'nano' model is almost certainly a mistake"))
    if size in ("vit_b", "vit_l") and not fm_cfg.get("warm_start") and profile_name == "spark":
        f.append(Finding("warn", "from-scratch ViT-B/L on Spark is slow; set fm.warm_start (Earth FM) to converge in days"))

    # DINOv2 cost knobs (the expensive objective) — steer toward the cheap path
    objective = str(fm_cfg.get("objective", "mae"))
    if objective == "dino":
        if size == "vit_l":
            f.append(Finding("warn", "DINOv2 on ViT-L is the maximal (~$1-4k) config; prefer fm=dino_vit_b unless the FM eval demands ViT-L"))
        ws_from = fm_cfg.get("warm_start_from")
        if not ws_from or str(ws_from) in ("null", "none"):
            f.append(Finding("warn", "DINOv2 without warm_start_from a MAE checkpoint runs many more epochs (the big cost lever) — set warm_start_from"))
        else:
            f.append(Finding("info", f"DINOv2 continuing from {ws_from} — the cheap path (few epochs)"))

    # warm-start reminder
    ws = fm_cfg.get("warm_start")
    if ws and ws not in ("null", "none"):
        f.append(Finding("info", f"stage the '{ws}' Earth-FM weights locally before launch (no auto-download)"))

    # license reminder for ESA products handled at ingest, surfaced here as a nudge
    f.append(Finding("info", "record per-product license in the manifest; review ESA PSA terms before redistribution"))

    if not any(x.severity in ("fail", "warn") for x in f):
        f.insert(0, Finding("info", "preflight clean — no blocking issues"))
    return f


def has_blocking(findings: list[Finding]) -> bool:
    return any(x.severity == "fail" for x in findings)
