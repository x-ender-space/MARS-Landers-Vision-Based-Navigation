"""TRNNavigator — error-state INS + gated sensor updates + pluggable vision heads."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from velarya.common.types import GateFlag, NavOutput
from velarya.estimator.ins import ErrorStateINS, quat_to_rot
from velarya.landing.fdir import SensorHealth, imu_saturated, nis_gate


@dataclass
class VisionFix:
    C: np.ndarray  # (3,) camera centre, world ENU (m)
    cov: np.ndarray  # (3,3) m², geometry-derived
    source: str
    R_wc: np.ndarray | None = None
    diag: dict[str, Any] = field(default_factory=dict)


class VisionHead(Protocol):
    name: str

    def __call__(self, image: np.ndarray, R_wc: np.ndarray, C_prior: np.ndarray, cov_prior: np.ndarray
                 ) -> VisionFix | None: ...


@dataclass
class NavigatorConfig:
    R_body_cam: np.ndarray = field(default_factory=lambda: np.eye(3))  # camera->body mounting
    gate_confidence: float = 0.997
    vision_alt_window_m: tuple[float, float] = (60.0, 12000.0)
    horizontal_only: bool = True  # monocular TRN: trust x/y, leave z to altimeter
    max_consecutive_rejects: int = 5
    gate_velocity: bool = True
    gate_altimeter: bool = True
    isolate_sensors: tuple[str, ...] = ("vision",)  # sensors that may be permanently isolated by FDIR
    cov_floor_m: float = 1.0  # never claim better than this 1σ (registration/map error floor)
    # Vision fixes share a slowly-varying map-tie error (map registration, DTM, camera model); fusing them
    # as independent shrinks P below that common error (real M2020 replay: σ 1.8 m vs 21 m actual).
    # Floor the horizontal position σ at the map-tie level — a conservative stand-in for a bias state.
    map_tie_sigma_m: float = 0.0


@dataclass
class VisionEvent:
    t: float
    accepted: bool
    reason: str
    nis: float
    fix: VisionFix | None
    prior_C: np.ndarray


class TRNNavigator:
    def __init__(self, ins: ErrorStateINS, vision: VisionHead | None = None, cfg: NavigatorConfig | None = None):
        self.ins = ins
        self.vision = vision
        self.cfg = cfg or NavigatorConfig()
        self.health = SensorHealth(max_consecutive=self.cfg.max_consecutive_rejects)
        self.t = 0.0
        self.events: list[VisionEvent] = []

    # ---- propagation ----
    def imu(self, accel: np.ndarray, gyro: np.ndarray, dt: float) -> bool:
        self.t += dt
        if imu_saturated(accel, gyro):  # Schiaparelli guard: never integrate a saturated sample
            self.health.report("imu", False)
            return False
        self.ins.predict(accel, gyro, dt)
        self.health.report("imu", True)
        return True

    def coast(self, dt: float) -> None:
        """Advance time without IMU (bench replay with truth-derived propagation handled outside)."""
        self.t += dt

    # ---- aiding ----
    def _gated(self, sensor: str, innov: np.ndarray, S: np.ndarray) -> tuple[bool, float]:
        isolable = sensor in self.cfg.isolate_sensors
        if isolable and not self.health.healthy(sensor):
            return False, np.inf
        ok, nis = nis_gate(innov, S, self.cfg.gate_confidence)
        if isolable:
            self.health.report(sensor, ok)
        return ok, nis

    def altimeter(self, alt_m: float, sigma_m: float) -> bool:
        if not self.cfg.gate_altimeter:
            self.ins.update_altimeter(alt_m, sigma_m)
            return True
        ok, _ = self._gated("altimeter", np.array([alt_m - self.ins.p[2]]), self.ins.P[2:3, 2:3] + sigma_m**2)
        if ok:
            self.ins.update_altimeter(alt_m, sigma_m)
        return ok

    def velocity(self, v: np.ndarray, cov3: np.ndarray) -> bool:
        if not self.cfg.gate_velocity:
            self.ins.update_velocity(v, cov3)
            return True
        ok, _ = self._gated("velocity", np.asarray(v) - self.ins.v, self.ins.P[3:6, 3:6] + cov3)
        if ok:
            self.ins.update_velocity(v, cov3)
        return ok

    def attitude(self, q_meas: np.ndarray, sigma_rad: float) -> None:
        self.ins.update_attitude(q_meas, sigma_rad)

    def camera_attitude(self) -> np.ndarray:
        return quat_to_rot(self.ins.q) @ self.cfg.R_body_cam

    def image(self, image: np.ndarray, *, R_wc: np.ndarray | None = None) -> VisionEvent:
        """Run the vision head at the INS prior and fuse the fix if it passes the χ² gate.

        ``R_wc`` overrides the camera attitude (e.g. the replayed flight CK in the benchmark).
        """
        C_prior = self.ins.p.copy()
        cov_prior = self.ins.P[:3, :3].copy()
        lo, hi = self.cfg.vision_alt_window_m
        if self.vision is None or not (lo <= C_prior[2] <= hi):
            ev = VisionEvent(self.t, False, "out_of_window", np.nan, None, C_prior)
            self.events.append(ev)
            return ev
        if not self.health.healthy("vision"):
            ev = VisionEvent(self.t, False, "isolated", np.nan, None, C_prior)
            self.events.append(ev)
            return ev
        R = self.camera_attitude() if R_wc is None else R_wc
        fix = self.vision(image, R, C_prior, cov_prior)
        if fix is None:
            ev = VisionEvent(self.t, False, "head_silent", np.nan, None, C_prior)
            self.events.append(ev)
            return ev
        cov = np.array(fix.cov, float)
        cov = cov + np.eye(3) * self.cfg.cov_floor_m**2
        if self.cfg.horizontal_only:
            z = np.array([fix.C[0], fix.C[1], self.ins.p[2]])
            cov = cov.copy()
            cov[2, :] = cov[:, 2] = 0.0
            cov[2, 2] = 1e8
            idx = slice(0, 2)
        else:
            z = np.asarray(fix.C, float)
            idx = slice(0, 3)
        innov = (z - self.ins.p)[idx]
        S = (self.ins.P[:3, :3] + cov)[idx, idx]
        ok, nis = self._gated("vision", innov, S)
        if ok:
            self.ins.update_position(z, cov)
            self._floor_horizontal()
        ev = VisionEvent(self.t, ok, "accepted" if ok else "nis_reject", nis, fix, C_prior)
        self.events.append(ev)
        return ev

    def _floor_horizontal(self) -> None:
        s2 = self.cfg.map_tie_sigma_m**2
        if s2 <= 0:
            return
        P = self.ins.P
        for i in (0, 1):
            if P[i, i] < s2:
                k = np.sqrt(s2 / max(P[i, i], 1e-12))
                P[i, :] *= k
                P[:, i] *= k
        self.ins.P = 0.5 * (P + P.T)

    # ---- output ----
    def output(self) -> NavOutput:
        flags = [GateFlag.OK] if self.health.healthy("vision") else [GateFlag.COASTING]
        return NavOutput(self.ins.p.copy(), self.ins.P[:3, :3].copy(), 1.0 if flags == [GateFlag.OK] else 0.1, flags)
