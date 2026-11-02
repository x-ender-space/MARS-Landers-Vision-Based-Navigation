"""The layered NIS/chi-square gross-error gate (TRN §10.4).

A confident wrong fix is mission-fatal (primary safety metric: P(gross error) < 1e-4), so
acceptance is layered, not "both heads must agree":

1. Per-measurement NIS (Mahalanobis) vs the IMU-propagated prior — ALWAYS on. Even a lone
   fix is checked against propagated dynamics, so single-head is valid (lower confidence),
   never blindly trusted. The prior is the silent third referee.
2. Cross-head check only when both fire: consistent -> fuse both; inconsistent -> the prior
   breaks the tie (accept the head consistent with the prediction, reject the other).
3. Availability expectation from the precomputed terrain: expected-and-silent or
   unexpected-and-firing lowers confidence and flags off-nominal (does not reject).
4. Temporal consistency over a window -> handled by the factor-graph estimator (Step 7).
5. Confidence reflects confirmations: both-consistent = high; one-head+prior = medium;
   none = coast on IMU/altimeter with honestly low confidence.

This module is pure numpy so it is exhaustively unit-testable with crafted covariances.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from scipy.stats import chi2

from velarya.common.types import GateFlag, PoseFix
from velarya.estimator.state import NavState


class ConfidenceLevel(str, Enum):
    HIGH = "high"  # both heads consistent with each other and the prior
    MEDIUM = "medium"  # one head, consistent with the prior
    LOW = "low"  # accepted but off-nominal
    COAST = "coast"  # nothing trustworthy -> coast on IMU/altimeter


@dataclass
class TerrainPrior:
    """Precomputed terrain expectation at the prior location (which head should fire)."""

    crater_density: float = 0.0  # >0 -> expect Head B
    texture: float = 0.0  # >0 -> expect Head A

    def expects(self, *, crater_thresh: float = 0.3, texture_thresh: float = 0.3) -> set[str]:
        exp: set[str] = set()
        if self.texture >= texture_thresh:
            exp.add("A")
        if self.crater_density >= crater_thresh:
            exp.add("B")
        return exp


@dataclass
class GateDecision:
    accepted: list[PoseFix] = field(default_factory=list)
    confidence: ConfidenceLevel = ConfidenceLevel.COAST
    flags: list[GateFlag] = field(default_factory=list)
    action: str = "coast"  # "fuse" | "coast"


def chi2_threshold(dof: int, alpha: float) -> float:
    """Upper chi-square critical value at significance ``alpha`` (tail probability)."""
    return float(chi2.ppf(1.0 - alpha, dof))


def nis(fix: PoseFix, predicted: NavState) -> float:
    """Normalized innovation squared of a position fix against the predicted state."""
    innov = np.asarray(fix.position_m, float) - predicted.position
    S = fix.position_cov() + predicted.position_cov
    return float(innov @ np.linalg.solve(S, innov))


def mahalanobis_between(a: PoseFix, b: PoseFix) -> float:
    """Squared Mahalanobis distance between two fixes (combined covariance)."""
    d = np.asarray(a.position_m, float) - np.asarray(b.position_m, float)
    S = a.position_cov() + b.position_cov()
    return float(d @ np.linalg.solve(S, d))


class GrossErrorGate:
    def __init__(
        self,
        *,
        nis_alpha: float = 1e-3,
        cross_alpha: float = 1e-3,
        dof: int = 3,
    ):
        self.nis_alpha = nis_alpha
        self.cross_alpha = cross_alpha
        self.dof = dof
        self._nis_thr = chi2_threshold(dof, nis_alpha)
        self._cross_thr = chi2_threshold(dof, cross_alpha)

    # --- layer 1 -----------------------------------------------------------------
    def _passes_prior(self, fix: PoseFix, predicted: NavState) -> bool:
        return nis(fix, predicted) <= self._nis_thr

    # --- main --------------------------------------------------------------------
    def evaluate(
        self,
        fixes: list[PoseFix],
        predicted: NavState,
        terrain_prior: TerrainPrior | None = None,
    ) -> GateDecision:
        flags: list[GateFlag] = []

        # Layer 1: every fix must be Mahalanobis-consistent with the propagated prior.
        survivors = [(f, nis(f, predicted)) for f in fixes if self._passes_prior(f, predicted)]

        if not survivors:
            return GateDecision(
                accepted=[], confidence=ConfidenceLevel.COAST,
                flags=[GateFlag.COASTING], action="coast",
            )

        by_source = {f.source: (f, n) for f, n in survivors}

        # Layer 2: cross-head check only when BOTH heads survived layer 1.
        if "A" in by_source and "B" in by_source:
            fa, na = by_source["A"]
            fb, nb = by_source["B"]
            if mahalanobis_between(fa, fb) <= self._cross_thr:
                accepted = [fa, fb]
                confidence = ConfidenceLevel.HIGH
            else:
                # inconsistent -> the prior breaks the tie (lower NIS wins)
                winner = fa if na <= nb else fb
                accepted = [winner]
                confidence = ConfidenceLevel.MEDIUM
                flags.append(GateFlag.CROSS_HEAD_INCONSISTENT)
        else:
            accepted = [survivors[0][0]]
            confidence = ConfidenceLevel.MEDIUM
            flags.append(GateFlag.SINGLE_HEAD)

        # Layer 3: availability expectation. Flags are always recorded for observability, but
        # confidence is only demoted for single-head fixes — two independent heads that agree
        # (HIGH) corroborate each other directly, which overrides a terrain prior expectation.
        if terrain_prior is not None:
            expected = terrain_prior.expects()
            fired = {f.source for f in accepted}
            single = len(accepted) == 1
            if expected - fired:  # expected a head that stayed silent
                flags.append(GateFlag.EXPECTED_SILENT)
                if single:
                    confidence = _demote(confidence)
            if fired - expected and expected:  # a head fired that wasn't expected
                flags.append(GateFlag.UNEXPECTED_FIRING)
                if single:
                    confidence = _demote(confidence)

        return GateDecision(
            accepted=accepted, confidence=confidence, flags=flags, action="fuse"
        )


def _demote(level: ConfidenceLevel) -> ConfidenceLevel:
    order = [
        ConfidenceLevel.COAST,
        ConfidenceLevel.LOW,
        ConfidenceLevel.MEDIUM,
        ConfidenceLevel.HIGH,
    ]
    i = order.index(level)
    return order[max(0, i - 1)]
