"""Results registry — every evaluation writes one machine-readable record (plan P0).

v1 kept results in prose (docs + memory) and ad-hoc ``.txt`` logs on the DGX, so numbers could not be
traced to the code, checkpoint, or data that produced them. A ``RunRecord`` pins all three:
git commit (+ dirty flag), config, artifact hashes (checkpoints / datasets), host, and metrics. Records
are append-only JSON files under ``results/registry/`` — diffable and greppable.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_ROOT = Path(os.environ.get("VELARYA_REGISTRY", Path(__file__).resolve().parents[2] / "results" / "registry"))


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=Path(__file__).resolve().parent, capture_output=True, text=True, timeout=5
        ).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def file_sha256(path: str | Path, *, max_bytes: int | None = None) -> str:
    """sha256 of a file (``max_bytes`` hashes only the head — for multi-GB checkpoints in a hurry)."""
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
            n += len(chunk)
            if max_bytes and n >= max_bytes:
                break
    return h.hexdigest() + ("" if not max_bytes else f":head{max_bytes}")


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return x


@dataclass
class RunRecord:
    name: str  # benchmark/experiment id, e.g. "lvs_metric/pose_align"
    metrics: dict[str, Any]
    config: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)  # label -> sha256
    notes: str = ""
    git_commit: str | None = None
    git_dirty: bool | None = None
    host: str = field(default_factory=platform.node)
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S%z"))

    def __post_init__(self) -> None:
        if self.git_commit is None:
            self.git_commit = _git("rev-parse", "--short", "HEAD")
            st = _git("status", "--porcelain")
            self.git_dirty = None if self.git_commit is None else bool(st)


def record_run(rec: RunRecord, root: str | Path | None = None) -> Path:
    root = Path(root) if root is not None else DEFAULT_ROOT
    root.mkdir(parents=True, exist_ok=True)
    stamp = rec.created.replace(":", "").replace("-", "")[:15]
    path = root / f"{stamp}_{rec.name.replace('/', '__')}.json"
    i = 1
    while path.exists():
        path = root / f"{stamp}_{rec.name.replace('/', '__')}_{i}.json"
        i += 1
    path.write_text(json.dumps(_jsonable(asdict(rec)), indent=2, sort_keys=True))
    return path


def load_runs(root: str | Path | None = None, name_prefix: str = "") -> list[dict]:
    root = Path(root) if root is not None else DEFAULT_ROOT
    if not root.exists():
        return []
    out = [json.loads(p.read_text()) for p in sorted(root.glob("*.json"))]
    return [r for r in out if r["name"].startswith(name_prefix)]


def latest(name: str, root: str | Path | None = None) -> dict | None:
    runs = [r for r in load_runs(root) if r["name"] == name]
    return runs[-1] if runs else None


def compare(name_prefix: str, metric_keys: list[str], root: str | Path | None = None) -> str:
    """Plain-text table of the latest record per name under ``name_prefix``."""
    latest_by: dict[str, dict] = {}
    for r in load_runs(root, name_prefix):
        latest_by[r["name"]] = r
    keys = ["name", *metric_keys, "git"]
    rows = [keys]
    for n, r in sorted(latest_by.items()):
        rows.append([n, *[_fmt(r["metrics"].get(k)) for k in metric_keys], f"{r.get('git_commit')}"])
    w = [max(len(str(row[i])) for row in rows) for i in range(len(keys))]
    return "\n".join("  ".join(str(c).ljust(w[i]) for i, c in enumerate(row)) for row in rows)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.3g}"
    return "-" if v is None else str(v)
