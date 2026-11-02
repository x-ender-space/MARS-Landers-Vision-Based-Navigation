"""The one canonical geodesy frame, pinned and content-hashed.

Plan risk #2: a single wrong assumption (areocentric vs areographic latitude, IAU rotation
version, areoid vs ellipsoid datum, longitude sign) silently sets a meters-scale floor on
the whole system. So the frame is defined ONCE here as a frozen, hashed object; every
artifact carries its ``frame_hash`` and a mismatch is a hard error downstream.

The heavier geodesy (ISIS/ASP transforms) lives in :mod:`velarya.geodesy`; this module owns
the definition + the pure-math conversions so they are laptop-testable with no toolchain.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

# IAU 2015 Mars rotation/shape constants (areocentric). Pin the report year explicitly so a
# constants change is a visible re-version event, never a silent drift.
IAU_REPORT = "IAU2015"
MARS_EQUATORIAL_RADIUS_M = 3_396_190.0  # a
MARS_POLAR_RADIUS_M = 3_376_200.0  # b
MARS_FLATTENING = (MARS_EQUATORIAL_RADIUS_M - MARS_POLAR_RADIUS_M) / MARS_EQUATORIAL_RADIUS_M


@dataclass(frozen=True)
class CanonicalFrame:
    """The single source of truth every product converts into."""

    name: str = "mars_areocentric_iau_moaereoid_east"
    latitude: str = "areocentric"  # internal latitude convention
    longitude: str = "east_positive_0_360"
    rotation_model: str = IAU_REPORT
    datum: str = "MOLA_areoid"
    equatorial_radius_m: float = MARS_EQUATORIAL_RADIUS_M
    polar_radius_m: float = MARS_POLAR_RADIUS_M

    def content_hash(self) -> str:
        """Stable hash over the canonical-frame definition (used as ``frame_hash``)."""
        blob = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


CANONICAL = CanonicalFrame()
FRAME_HASH = CANONICAL.content_hash()


def areographic_to_areocentric(lat_deg: float) -> float:
    """Convert areographic (mapping) latitude to areocentric (geometric) latitude."""
    f = MARS_FLATTENING
    lat = math.radians(lat_deg)
    return math.degrees(math.atan((1.0 - f) ** 2 * math.tan(lat)))


def areocentric_to_areographic(lat_deg: float) -> float:
    """Inverse of :func:`areographic_to_areocentric`."""
    f = MARS_FLATTENING
    lat = math.radians(lat_deg)
    return math.degrees(math.atan(math.tan(lat) / (1.0 - f) ** 2))


def normalize_longitude_east(lon_deg: float) -> float:
    """Coerce any longitude to east-positive in [0, 360)."""
    return lon_deg % 360.0


def assert_frame(frame_hash: str) -> None:
    """Hard error if an artifact's frame hash does not match the canonical frame."""
    if frame_hash != FRAME_HASH:
        raise ValueError(
            f"frame_hash mismatch: artifact='{frame_hash}' canonical='{FRAME_HASH}'. "
            f"Every artifact must be expressed in the one canonical frame "
            f"({CANONICAL.name}). Convert it before use."
        )
