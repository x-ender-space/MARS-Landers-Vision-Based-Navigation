"""Shared contracts used across the whole program.

These dataclasses are the seams between subsystems: data tiles, descent frames, state
priors, and the all-important :class:`~velarya.common.types.PoseFix` whose covariance is
*metric and geometry-derived* (never a cosine score). Build first; everything depends on it.
"""

from velarya.common.types import (
    BBox,
    DescentFrame,
    GateFlag,
    NavOutput,
    PoseFix,
    StatePrior,
    Tile,
)

__all__ = [
    "BBox",
    "DescentFrame",
    "GateFlag",
    "NavOutput",
    "PoseFix",
    "StatePrior",
    "Tile",
]
