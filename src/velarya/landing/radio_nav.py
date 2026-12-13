"""MARCONI radio-navigation — one-way ranging from the Mars relay/navigation constellation.

MARCONI is ESA's planned Mars relay+nav infrastructure (LightShip-class beacons, ~6000 km orbits) that
broadcasts a GNSS-like signal; the lander derives one-way pseudoranges, usable only AFTER entry blackout.
Accuracy ~100 m real-time, →~10 m fused with IMU + laser altimeter. This module models the constellation,
beacon visibility, pseudorange measurements (with a common clock/ephemeris bias), and a multilateration
position fix. Standalone; feeds `ErrorStateINS.update_range` (per beacon) or `update_position` (the fix).
The filter must USE it when available but never DEPEND on it (graceful degradation).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MarconiConstellation:
    beacon_pos: np.ndarray                      # (N,3) beacon positions in the local nav frame (m)
    range_sigma_m: float = 50.0                 # per-range thermal/measurement noise
    clock_bias_sigma_m: float = 30.0            # common one-way clock/ephemeris bias (per epoch)
    min_elevation_deg: float = 10.0             # a beacon must be this far above the local horizon
    available_after_blackout: bool = True
    _bias: float = field(default=0.0, init=False)

    def visible(self, pos: np.ndarray) -> np.ndarray:
        """Indices of beacons above the elevation mask from ``pos`` (local up = +z)."""
        pos = np.asarray(pos, float)
        los = self.beacon_pos - pos
        rng = np.linalg.norm(los, axis=1) + 1e-9
        elev = np.degrees(np.arcsin(np.clip(los[:, 2] / rng, -1, 1)))   # +z is up in the nav frame
        return np.where(elev >= self.min_elevation_deg)[0]

    def measure(self, true_pos: np.ndarray, rng: np.random.Generator, *, in_blackout: bool = False):
        """One-way pseudoranges to visible beacons: true range + common bias + per-range noise.

        Returns ``(indices, pseudoranges)``; empty during blackout or with no visible beacons.
        """
        if in_blackout and self.available_after_blackout:
            return np.array([], int), np.array([])
        idx = self.visible(true_pos)
        if len(idx) == 0:
            return idx, np.array([])
        self._bias = rng.normal(0, self.clock_bias_sigma_m)             # fresh common bias per epoch
        true_r = np.linalg.norm(self.beacon_pos[idx] - np.asarray(true_pos, float), axis=1)
        pr = true_r + self._bias + rng.normal(0, self.range_sigma_m, len(idx))
        return idx, pr

    def position_fix(self, idx: np.ndarray, pseudoranges: np.ndarray, guess: np.ndarray,
                     iters: int = 8) -> tuple[np.ndarray, np.ndarray] | None:
        """Gauss-Newton multilateration (solves position + common clock bias). Needs >=4 ranges.

        Returns ``(position, cov3x3)`` or None if under-determined / non-convergent.
        """
        if len(idx) < 4:
            return None
        B = self.beacon_pos[idx]
        x = np.array([*np.asarray(guess, float)[:3], 0.0])              # [pos(3), bias]
        for _ in range(iters):
            d = x[:3] - B
            r = np.linalg.norm(d, axis=1) + 1e-9
            pred = r + x[3]
            H = np.column_stack([d / r[:, None], np.ones(len(idx))])    # d(pred)/d[pos,bias]
            res = pseudoranges - pred
            try:
                dx = np.linalg.lstsq(H, res, rcond=None)[0]
            except np.linalg.LinAlgError:
                return None
            x = x + dx
            if np.linalg.norm(dx) < 1e-3:
                break
        d = x[:3] - B
        r = np.linalg.norm(d, axis=1) + 1e-9
        H = np.column_stack([d / r[:, None], np.ones(len(idx))])
        cov = (self.range_sigma_m**2) * np.linalg.inv(H.T @ H)
        return x[:3], cov[:3, :3]


def default_constellation(center_nav: np.ndarray | None = None, altitude_m: float = 6_000_000.0,
                          radius_scale: float = 1.0) -> MarconiConstellation:
    """The proposed 4+2 MARCONI layout, placed as beacons high above the nav-frame origin."""
    c = np.zeros(3) if center_nav is None else np.asarray(center_nav, float)
    R = altitude_m * radius_scale
    plane1 = [np.radians(a) for a in (0, 90, 180, 270)]
    b1 = [[R * np.cos(a) * 0.4, R * np.sin(a) * 0.4, R] for a in plane1]   # 4 on one plane
    b2 = [[R * 0.4, 0, R * 0.9], [-R * 0.4, 0, R * 0.9]]                   # 2 complementary
    return MarconiConstellation(beacon_pos=c + np.array(b1 + b2))
