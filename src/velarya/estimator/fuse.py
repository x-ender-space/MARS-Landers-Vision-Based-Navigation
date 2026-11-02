"""Estimator facade: predict -> gate -> fuse surviving measurements -> NavOutput.

This is the per-frame entry the runtime calls (TRN §3 steps 7-9). It wires the gross-error
gate to the EKF and maps the gate's confidence to a calibrated scalar handed downstream.
"""

from __future__ import annotations

import numpy as np

from velarya.common.types import NavOutput, PoseFix
from velarya.estimator.ekf import PhaseAwareEKF
from velarya.estimator.gate import (
    ConfidenceLevel,
    GrossErrorGate,
    TerrainPrior,
)

# Calibrated confidence scalars per level (refined later against reliability diagrams).
_CONF_SCALAR = {
    ConfidenceLevel.HIGH: 0.95,
    ConfidenceLevel.MEDIUM: 0.7,
    ConfidenceLevel.LOW: 0.4,
    ConfidenceLevel.COAST: 0.1,
}


class Estimator:
    def __init__(
        self,
        ekf: PhaseAwareEKF,
        gate: GrossErrorGate | None = None,
    ):
        self.ekf = ekf
        self.gate = gate or GrossErrorGate()

    def step(
        self,
        frame_fixes: list[PoseFix],
        *,
        dt: float,
        imu_delta: np.ndarray | None = None,
        altimeter: tuple[float, float] | None = None,
        terrain_prior: TerrainPrior | None = None,
    ) -> NavOutput:
        # 1. propagate the prior (this prediction is the gate's referee)
        self.ekf.predict(dt, imu_delta)
        predicted = self.ekf.state

        # 2. altimeter is an independent measurement, always fused (not gated by vision logic)
        if altimeter is not None:
            self.ekf.update_altimeter(*altimeter)

        # 3. gate the vision measurements against the propagated prior
        decision = self.gate.evaluate(frame_fixes, predicted, terrain_prior)

        # 4. fuse survivors
        for fix in decision.accepted:
            self.ekf.update(fix)

        return NavOutput(
            position=self.ekf.state.position.copy(),
            covariance=self.ekf.state.position_cov.copy(),
            confidence_calibrated=_CONF_SCALAR[decision.confidence],
            gate_flags=decision.flags,
        )
