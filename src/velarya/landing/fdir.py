"""FDIR — fault detection & isolation for the EDL sensor suite.

The Schiaparelli lesson: an IMU *saturated* after parachute deploy, fed a bad attitude/altitude into the
filter, and the lander fired its thrusters early and crashed. FDIR guards against exactly this:
  * `imu_saturated` — reject IMU samples beyond the sensor's measurement range (don't integrate garbage).
  * `nis_gate` — normalized-innovation-squared chi-square test on every measurement update (reject outliers).
  * `SensorHealth` — count consecutive rejects per sensor and ISOLATE a persistently-faulted sensor so the
    filter stops trusting it and degrades gracefully to the remaining sensors.
Standalone; pairs with the estimator's gross-error gate (which does the cross-head corroboration).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import chi2


def imu_saturated(accel: np.ndarray, gyro: np.ndarray,
                  accel_limit_ms2: float = 160.0, gyro_limit_rads: float = 10.0) -> bool:
    """True if any accel/gyro channel is at/over the sensor range (the Schiaparelli failure mode)."""
    return bool(np.any(np.abs(accel) >= accel_limit_ms2) or np.any(np.abs(gyro) >= gyro_limit_rads))


def nis_gate(innov: np.ndarray, S: np.ndarray, confidence: float = 0.997) -> tuple[bool, float]:
    """Chi-square innovation gate. Returns (accept, nis). Rejects measurements with improbable innovation."""
    innov = np.atleast_1d(np.asarray(innov, float))
    try:
        nis = float(innov @ np.linalg.solve(S, innov))
    except np.linalg.LinAlgError:
        return False, np.inf
    thresh = float(chi2.ppf(confidence, df=len(innov)))
    return nis <= thresh, nis


@dataclass
class SensorHealth:
    """Per-sensor consecutive-reject counter with isolation after ``max_consecutive`` rejects."""
    max_consecutive: int = 5
    _rejects: dict = field(default_factory=dict)
    _faulted: set = field(default_factory=set)

    def report(self, sensor: str, accepted: bool) -> None:
        if accepted:
            self._rejects[sensor] = 0
        else:
            self._rejects[sensor] = self._rejects.get(sensor, 0) + 1
            if self._rejects[sensor] >= self.max_consecutive:
                self._faulted.add(sensor)

    def healthy(self, sensor: str) -> bool:
        return sensor not in self._faulted

    @property
    def faulted(self) -> set:
        return set(self._faulted)
