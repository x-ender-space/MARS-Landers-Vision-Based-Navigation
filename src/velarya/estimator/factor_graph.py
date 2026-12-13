"""Fixed-lag smoother — the robust trajectory-optimization upgrade (TRN §10, §10.4 layer 4).

GTSAM is the production backend; this is a self-contained numpy fixed-lag smoother with the
same role so the temporal-consistency layer is testable on the laptop. It maintains a sliding
window of constant-velocity states linked by between-factors (process model) and constrained
by unary position measurements, and solves the windowed MAP estimate (linear-Gaussian ->
normal equations). One anomalous frame cannot inject a gross error because the whole window is
optimized jointly.

Same surface as PhaseAwareEKF (predict / update / current state) so Estimator can use either.
"""

from __future__ import annotations

import numpy as np

from velarya.common.types import PoseFix
from velarya.estimator.state import NavState, Phase, ProcessModelRegistry


class FixedLagSmoother:
    def __init__(
        self,
        state: NavState,
        registry: ProcessModelRegistry | None = None,
        *,
        window: int = 8,
    ):
        self.registry = registry or ProcessModelRegistry()
        self.window = window
        self._means: list[np.ndarray] = [state.mean.copy()]
        self._dts: list[float] = []
        self._meas: dict[int, list[PoseFix]] = {}
        self._prior_mean = state.mean.copy()
        self._prior_cov = state.cov.copy()
        self.phase = state.phase
        self._cov = state.cov.copy()

    def set_phase(self, phase: Phase) -> None:
        self.phase = phase

    def predict(self, dt: float, imu_delta: np.ndarray | None = None) -> None:
        F, _ = self.registry.get(self.phase)(dt)
        m = F @ self._means[-1]
        if imu_delta is not None:
            m = m + imu_delta
        self._means.append(m)
        self._dts.append(dt)
        self._trim()

    def update(self, fix: PoseFix) -> None:
        k = len(self._means) - 1
        self._meas.setdefault(k, []).append(fix)
        self._solve()

    def update_altimeter(self, altitude_m: float, sigma_m: float) -> None:
        """Altimeter as a unary z-measurement (huge x,y variance so only z is constrained)."""
        big = 1e12
        cov = np.diag([big, big, sigma_m**2])
        m = self._means[-1].copy()
        fix = PoseFix(
            position_m=np.array([m[0], m[1], altitude_m]),
            covariance=cov,
            frame="alt",
            confidence=1.0,
            source="ALT",
        )
        self.update(fix)

    @property
    def state(self) -> NavState:
        return NavState(mean=self._means[-1].copy(), cov=self._cov.copy(), phase=self.phase)

    # --- internals ---------------------------------------------------------------
    def _trim(self) -> None:
        excess = len(self._means) - self.window
        if excess > 0:
            self._means = self._means[excess:]
            self._dts = self._dts[excess:]
            self._meas = {k - excess: v for k, v in self._meas.items() if k - excess >= 0}
            # the new window anchor inherits a (loose) prior
            self._prior_mean = self._means[0].copy()

    def _solve(self) -> None:
        """Gauss-Newton (one linear step; the system is linear-Gaussian) over the window."""
        n_nodes = len(self._means)
        d = self._means[0].shape[0]
        N = n_nodes * d
        H = np.zeros((N, N))  # information matrix
        b = np.zeros(N)

        def blk(i):
            return slice(i * d, (i + 1) * d)

        x = np.concatenate(self._means)

        # anchor prior on node 0
        P0 = np.linalg.inv(self._prior_cov + np.eye(d) * 1e-9)
        H[blk(0), blk(0)] += P0
        b[blk(0)] += P0 @ self._prior_mean

        # between-factors (process model)
        for i in range(n_nodes - 1):
            F, Q = self.registry.get(self.phase)(self._dts[i])
            Qi = np.linalg.inv(Q + np.eye(d) * 1e-9)
            # residual: x_{i+1} - F x_i = 0
            Hi = np.zeros((2 * d, 2 * d))
            J = np.zeros((d, 2 * d))
            J[:, :d] = -F
            J[:, d:] = np.eye(d)
            Hi = J.T @ Qi @ J
            H[blk(i), blk(i)] += Hi[:d, :d]
            H[blk(i), blk(i + 1)] += Hi[:d, d:]
            H[blk(i + 1), blk(i)] += Hi[d:, :d]
            H[blk(i + 1), blk(i + 1)] += Hi[d:, d:]

        # unary position measurements
        for k, fixes in self._meas.items():
            for fix in fixes:
                R = np.linalg.inv(fix.position_cov() + np.eye(3) * 1e-9)
                Hk = np.zeros((d, d))
                Hk[:3, :3] = R
                H[blk(k), blk(k)] += Hk
                bk = np.zeros(d)
                bk[:3] = R @ np.asarray(fix.position_m, float)
                b[blk(k)] += bk

        x = np.linalg.solve(H + np.eye(N) * 1e-9, b)
        self._means = [x[blk(i)].copy() for i in range(n_nodes)]
        cov_full = np.linalg.inv(H + np.eye(N) * 1e-9)
        self._cov = cov_full[blk(n_nodes - 1), blk(n_nodes - 1)]
