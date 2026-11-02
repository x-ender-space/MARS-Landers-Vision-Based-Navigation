"""Benchmark data model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from velarya.geometry.camera import PinholeCamera
from velarya.geometry.terrain import TerrainMap, TerrainPyramid


@dataclass
class BenchFrame:
    t: float  # seconds since sequence start
    image: np.ndarray  # (H,W) float, already oriented/undistorted to ``camera``
    C_true: np.ndarray  # (3,) camera centre truth, ENU m
    R_wc_true: np.ndarray  # (3,3) camera attitude truth (best available: CK ∘ calibrated mount)
    R_wc_nav: np.ndarray  # (3,3) camera attitude as the navigator would know it
    ground_z: float = 0.0  # terrain height under the camera (for AGL)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def agl(self) -> float:
        return float(self.C_true[2] - self.ground_z)


@dataclass
class BenchSequence:
    name: str
    frames: list[BenchFrame]
    terrain: TerrainMap | TerrainPyramid
    camera: PinholeCamera
    is_real: bool
    # optional dense truth trajectory for INS replay
    t_truth: np.ndarray | None = None  # (T,)
    P_truth: np.ndarray | None = None  # (T,3)
    V_truth: np.ndarray | None = None  # (T,3)
    meta: dict[str, Any] = field(default_factory=dict)

    def split(self, fold: int, k: int = 2) -> tuple[list[int], list[int]]:
        """Interleaved k-fold split: (calibration indices, test indices)."""
        idx = np.arange(len(self.frames))
        test = idx[idx % k == fold]
        cal = idx[idx % k != fold]
        return cal.tolist(), test.tolist()
