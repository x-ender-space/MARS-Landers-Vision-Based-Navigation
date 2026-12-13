"""Estimator state + phase-aware process models (TRN §10).

Parachute, powered descent, and terminal phases have different dynamics; one process model
will not cover all, so (F, Q) are looked up per phase. State is [pos(3), vel(3)] in the
canonical frame; richer states (attitude, biases) extend this without changing the gate.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import numpy as np

from velarya.common.frames import FRAME_HASH


class Phase(str, Enum):
    PARACHUTE = "parachute"
    POWERED = "powered"
    TERMINAL = "terminal"


@dataclass
class NavState:
    mean: np.ndarray  # (n,), position is mean[:3]
    cov: np.ndarray  # (n, n)
    phase: Phase = Phase.PARACHUTE
    frame_hash: str = FRAME_HASH

    @property
    def position(self) -> np.ndarray:
        return self.mean[:3]

    @property
    def position_cov(self) -> np.ndarray:
        return self.cov[:3, :3]


# A process model returns (F, Q) for a given dt: F is the state-transition, Q the noise.
ProcessModel = Callable[[float], tuple[np.ndarray, np.ndarray]]


def constant_velocity_model(accel_psd: float) -> ProcessModel:
    """6-state constant-velocity model; accel_psd is the process-noise spectral density."""

    def model(dt: float) -> tuple[np.ndarray, np.ndarray]:
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        q = accel_psd
        # standard continuous-white-noise-acceleration discretization
        Q = np.zeros((6, 6))
        Q[:3, :3] = np.eye(3) * (q * dt**3 / 3.0)
        Q[:3, 3:] = np.eye(3) * (q * dt**2 / 2.0)
        Q[3:, :3] = np.eye(3) * (q * dt**2 / 2.0)
        Q[3:, 3:] = np.eye(3) * (q * dt)
        return F, Q

    return model


class ProcessModelRegistry:
    """Phase -> process model. Defaults reflect rougher dynamics under parachute/terminal."""

    def __init__(self, models: dict[Phase, ProcessModel] | None = None):
        self._models = models or {
            Phase.PARACHUTE: constant_velocity_model(accel_psd=4.0),
            Phase.POWERED: constant_velocity_model(accel_psd=1.0),
            Phase.TERMINAL: constant_velocity_model(accel_psd=9.0),
        }

    def get(self, phase: Phase) -> ProcessModel:
        return self._models[phase]
