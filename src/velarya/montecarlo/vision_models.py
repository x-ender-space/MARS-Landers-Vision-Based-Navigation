"""Vision-TRN measurement error models for Monte-Carlo."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class VisionSample:
    ok: bool
    err_xy: np.ndarray  # (2,) fix - truth
    sigma: float  # claimed 1σ (m) the head would report


class VisionErrorModel(Protocol):
    name: str

    def sample(self, rng: np.random.Generator, agl: float) -> VisionSample: ...


@dataclass
class GaussianVision:
    """v1 assumption: always-honest Gaussian fix, σ ~ U(0.7,1.6)·σ0, frame dropout."""

    sigma0: float = 2.0
    dropout: float = 0.10
    name: str = "gaussian_v1"

    def sample(self, rng, agl):
        if rng.random() < self.dropout:
            return VisionSample(False, np.zeros(2), np.inf)
        s = self.sigma0 * rng.uniform(0.7, 1.6)
        return VisionSample(True, rng.normal(0, s, 2), s)


@dataclass
class EmpiricalVision:
    """Bootstrap from benchmark per-frame results: (agl, status, err_h, sigma_h) rows."""

    agl: np.ndarray
    fixed: np.ndarray  # bool
    err_h: np.ndarray
    sigma_h: np.ndarray
    band_m: float = 400.0  # resample rows within ±band of the queried altitude (widened if sparse)
    name: str = "empirical"
    # Real fixes share a slowly varying map-tie error; resampling rows independently would let many
    # fixes average it away. ``map_tie_sigma_m`` splits each error into a per-trial common bias (drawn
    # at ``new_trial``) plus the remaining independent part, keeping the per-fix error magnitude.
    map_tie_sigma_m: float = 0.0
    _bias: np.ndarray = field(default_factory=lambda: np.zeros(2), repr=False)

    def new_trial(self, rng: np.random.Generator) -> None:
        self._bias = rng.normal(0, self.map_tie_sigma_m, 2) if self.map_tie_sigma_m > 0 else np.zeros(2)

    @classmethod
    def from_rows(cls, rows: list[dict], name: str = "empirical") -> EmpiricalVision:
        agl = np.array([r["agl"] for r in rows], float)
        fixed = np.array([r["status"] == "fix" for r in rows], bool)
        err = np.array([r.get("err_h", np.nan) for r in rows], float)
        sig = np.array([r.get("sigma_h", np.nan) for r in rows], float)
        if len(agl) == 0:
            raise ValueError("no benchmark rows")
        return cls(agl, fixed, err, sig, name=name)

    def sample(self, rng, agl):
        band = self.band_m
        idx = np.nonzero(np.abs(self.agl - agl) <= band)[0]
        while len(idx) < 5 and band < 1e5:
            band *= 2
            idx = np.nonzero(np.abs(self.agl - agl) <= band)[0]
        if len(idx) == 0:
            idx = np.arange(len(self.agl))
        i = int(rng.choice(idx))
        if not self.fixed[i] or not np.isfinite(self.err_h[i]):
            return VisionSample(False, np.zeros(2), np.inf)
        th = rng.uniform(0, 2 * np.pi)
        e = float(self.err_h[i])
        if self.map_tie_sigma_m > 0:  # keep E|err|² ≈ row error²: independent part shrinks by the bias share
            e_ind = np.sqrt(max(e**2 - 2 * self.map_tie_sigma_m**2, 0.0))
            err = self._bias + e_ind * np.array([np.cos(th), np.sin(th)])
        else:
            err = e * np.array([np.cos(th), np.sin(th)])
        return VisionSample(True, err, float(self.sigma_h[i]))
