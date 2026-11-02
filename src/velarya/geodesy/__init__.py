"""Phase-0 geodesy: the canonical frame + projections + a round-trip validation.

The canonical frame is defined in :mod:`velarya.common.frames` (pinned IAU model, MOLA areoid,
areocentric, east-positive). This package adds the projections every product converts into and
the round-trip check that catches a wrong frame assumption before it sets a meters-scale floor
on the whole system (TRN §5, plan risk #2).
"""

from velarya.common.frames import CANONICAL, FRAME_HASH, CanonicalFrame
from velarya.geodesy.projection import (
    equirectangular_forward,
    equirectangular_inverse,
    validate_frame_roundtrip,
)

__all__ = [
    "CANONICAL",
    "FRAME_HASH",
    "CanonicalFrame",
    "equirectangular_forward",
    "equirectangular_inverse",
    "validate_frame_roundtrip",
]
