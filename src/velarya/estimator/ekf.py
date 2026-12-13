"""Phase-aware EKF (the MVP estimator; GTSAM factor graph is the Step-7 upgrade).

Vision measurements are metric position fixes with covariance from geometry + registration
(never cosine). The process model switches by descent phase. The EKF does the arithmetic;
the gross-error gate (gate.py) decides what is even allowed to update it.
"""

from __future__ import annotations

import numpy as np

from velarya.common.types import PoseFix
from velarya.estimator.state import NavState, Phase, ProcessModelRegistry


class PhaseAwareEKF:
    def __init__(self, state: NavState, registry: ProcessModelRegistry | None = None):
        self.state = state
        self.registry = registry or ProcessModelRegistry()

    def set_phase(self, phase: Phase) -> None:
        self.state.phase = phase

    def predict(self, dt: float, imu_delta: np.ndarray | None = None) -> None:
        F, Q = self.registry.get(self.state.phase)(dt)
        mean = F @ self.state.mean
        if imu_delta is not None:
            mean = mean + imu_delta  # IMU-propagated control increment
        cov = F @ self.state.cov @ F.T + Q
        self.state = NavState(mean=mean, cov=cov, phase=self.state.phase)

    def _update_linear(self, z: np.ndarray, H: np.ndarray, R: np.ndarray) -> None:
        innov = z - H @ self.state.mean
        S = H @ self.state.cov @ H.T + R
        K = self.state.cov @ H.T @ np.linalg.inv(S)
        mean = self.state.mean + K @ innov
        n = self.state.cov.shape[0]
        cov = (np.eye(n) - K @ H) @ self.state.cov
        self.state = NavState(mean=mean, cov=cov, phase=self.state.phase)

    def update(self, fix: PoseFix) -> None:
        """Position-fix update; covariance is the fix's metric (geometry+registration) cov."""
        n = self.state.cov.shape[0]
        H = np.zeros((3, n))
        H[:3, :3] = np.eye(3)
        self._update_linear(np.asarray(fix.position_m, float), H, fix.position_cov())

    def update_altimeter(self, altitude_m: float, sigma_m: float) -> None:
        n = self.state.cov.shape[0]
        H = np.zeros((1, n))
        H[0, 2] = 1.0  # z is altitude
        self._update_linear(np.array([altitude_m]), H, np.array([[sigma_m**2]]))
