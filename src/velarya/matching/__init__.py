"""Correspondence matchers (live descent frame ↔ rendered reference) + metric pose solvers.

The plan's P3: before training a Mars-specific matcher, measure strong off-the-shelf matchers
zero-shot on the real-frame benchmark. Every matcher shares one interface, so the benchmark can swap
them freely; ``match_to_fix`` lifts any matcher's output to a metric camera-centre fix through the
reference's 3-D points.
"""

from velarya.matching.base import Matcher, Matches, available_matchers, get_matcher
from velarya.matching.pose_solver import position_from_bearings, solve_pnp

__all__ = ["Matcher", "Matches", "available_matchers", "get_matcher", "position_from_bearings", "solve_pnp"]
