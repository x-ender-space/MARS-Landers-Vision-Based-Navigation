"""Phase-aware estimator + the layered gross-error gate (TRN §10).

Two independent vision measurements (Head A, Head B) are fused with IMU + altimeter in a
phase-aware filter, but only after the layered statistical-consistency gate (§10.4) — the
single most safety-critical logic in the program. Governing rule: better to skip a frame
than ship a wrong fix.
"""

from velarya.estimator.gate import (
    ConfidenceLevel,
    GateDecision,
    GrossErrorGate,
    TerrainPrior,
    chi2_threshold,
    nis,
)
from velarya.estimator.state import NavState, Phase, ProcessModelRegistry

__all__ = [
    "ConfidenceLevel",
    "GateDecision",
    "GrossErrorGate",
    "TerrainPrior",
    "chi2_threshold",
    "nis",
    "NavState",
    "Phase",
    "ProcessModelRegistry",
]
