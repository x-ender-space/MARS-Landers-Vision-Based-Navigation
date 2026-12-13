"""Core data contracts.

Design principle #3 (from the plan) lives here: a measurement carries a *metric*
covariance derived from geometry, and a *separate* ``confidence`` scalar that is only ever
a gate input. The two are different fields so the "covariance != cosine score" rule is
enforced by the type, not by discipline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

# The one canonical geodesy frame name. Anything carrying coordinates must name its frame
# so a mismatch is catchable; see velarya.common.frames / velarya.geodesy.frame.
DEFAULT_FRAME = "mars_areocentric_iau_moaereoid_east"


@dataclass(frozen=True)
class BBox:
    """Axis-aligned bounds in a named frame (projected meters or degrees per product)."""

    minx: float
    miny: float
    maxx: float
    maxy: float
    frame: str = DEFAULT_FRAME

    @property
    def centroid(self) -> tuple[float, float]:
        return (0.5 * (self.minx + self.maxx), 0.5 * (self.miny + self.maxy))


@dataclass
class Tile:
    """An orbital reference tile fed to the FM.

    ``img`` is (C, H, W); ``band_ids`` indexes the band-type embedding (len == C).
    ``norm_stats`` is the frozen per-band normalization recovered from the manifest, so
    normalization is identical at train and inference time.
    """

    img: np.ndarray
    band_ids: np.ndarray
    gsd_m: float
    bounds: BBox | None = None
    norm_stats: dict | None = None
    tile_id: str | None = None


@dataclass
class DescentFrame:
    """A single descent-camera frame plus the metadata the matcher needs.

    ``pose_label`` is present only for supervised/auto-labeled data (synthetic frames and
    flywheel-labeled real frames); it is ``None`` at inference.
    """

    img: np.ndarray
    gsd_m: float
    altitude_m: float
    intrinsics: dict | None = None
    pose_label: np.ndarray | None = None
    frame_id: str | None = None


@dataclass
class StatePrior:
    """The IMU-propagated prior that gates space (the ellipse) and scale (the GSD)."""

    mean: np.ndarray  # state mean, position first 3 entries are meters in `frame`
    cov: np.ndarray  # state covariance
    frame: str = DEFAULT_FRAME

    def position(self) -> np.ndarray:
        return self.mean[:3]

    def position_cov(self) -> np.ndarray:
        return self.cov[:3, :3]

    def ellipse_radius_m(self, n_sigma: float = 3.0) -> float:
        """Conservative spatial-gate radius: n-sigma of the largest position axis."""
        eigvals = np.linalg.eigvalsh(self.position_cov())
        return float(n_sigma * np.sqrt(max(eigvals.max(), 0.0)))

    def expected_gsd(self, focal_px: float, frame_height_px: float) -> float:
        """Map altitude -> expected ground sample distance (selects the pyramid level)."""
        alt = float(self.mean[2])
        return alt / focal_px if focal_px > 0 else float("nan")


@dataclass
class PoseFix:
    """A single metric position measurement from a nav head.

    ``covariance`` is metric (meters^2), derived from geometry (reprojection/alignment
    Jacobian) and already summed with the map registration covariance. ``confidence`` is a
    separate calibrated scalar used ONLY by the gate — never as sigma.
    """

    position_m: np.ndarray  # (3,)
    covariance: np.ndarray  # (3, 3) or (6, 6)
    frame: str
    confidence: float
    source: str  # "A" | "B"
    n_inliers: int = 0

    def position_cov(self) -> np.ndarray:
        return self.covariance[:3, :3]


class GateFlag(str, Enum):
    """Off-nominal conditions surfaced by the gross-error gate (plan §F / TRN §10.4)."""

    OK = "ok"
    SINGLE_HEAD = "single_head"
    CROSS_HEAD_INCONSISTENT = "cross_head_inconsistent"
    EXPECTED_SILENT = "expected_silent"
    UNEXPECTED_FIRING = "unexpected_firing"
    COASTING = "coasting"


@dataclass
class NavOutput:
    """The estimator's per-step output handed to the HDA subsystem."""

    position: np.ndarray
    covariance: np.ndarray
    confidence_calibrated: float
    gate_flags: list[GateFlag] = field(default_factory=list)
    hazard_prior: np.ndarray | None = None
