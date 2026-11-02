"""Auto-detect the execution profile when none is given explicitly.

Resolution order (first hit wins):

1. ``VELARYA_PROFILE`` env var (explicit override always wins).
2. GPU model: a ``GB10`` device -> ``spark``; an ``H100`` device -> ``cloud``.
3. Presence of the ISIS toolchain on PATH -> ``spark``.
4. Fallback -> ``laptop`` (the safe default: no downloads, no training).

This is intentionally heuristic and only chooses a *default*; the profile is always
overridable from the CLI (``profile=spark``). Detection must never download or train.
"""

from __future__ import annotations

import os
import shutil
import subprocess

VALID_PROFILES = ("laptop", "spark", "cloud")


def _gpu_name() -> str:
    """Best-effort GPU model string; empty when no GPU / no nvidia-smi."""
    if shutil.which("nvidia-smi") is None:
        return ""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (subprocess.SubprocessError, OSError):
        return ""
    return out.stdout.strip()


def detect_profile() -> str:
    """Return the auto-detected profile name (one of :data:`VALID_PROFILES`)."""
    explicit = os.environ.get("VELARYA_PROFILE", "").strip().lower()
    if explicit in VALID_PROFILES:
        return explicit

    gpu = _gpu_name().upper()
    if "GB10" in gpu:
        return "spark"
    if "H100" in gpu:
        return "cloud"

    if shutil.which("isisversion") is not None or shutil.which("jigsaw") is not None:
        return "spark"

    return "laptop"
