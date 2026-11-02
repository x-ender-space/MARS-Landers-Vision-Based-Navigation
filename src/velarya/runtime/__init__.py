"""v2 runtime: one navigator that owns the INS, the gates, and the vision heads (plan P0).

In v1 the validated pieces (coarse->fine Head A, ErrorStateINS, FDIR) were only composed inside
one-off DGX scripts; the package runtime still used the v1 pixel aligner and the position-only EKF.
``TRNNavigator`` is the single composition used by the benchmark, the Monte-Carlo campaign and the
rehearsals, so every number is produced by the same code that would fly.
"""

from velarya.runtime.navigator import NavigatorConfig, TRNNavigator, VisionFix
from velarya.runtime.vision import (
    CandidateSearch,
    MatcherHead,
    NadirTranslationHead,
    PoseAlignHead,
)

__all__ = [
    "CandidateSearch",
    "MatcherHead",
    "NadirTranslationHead",
    "NavigatorConfig",
    "PoseAlignHead",
    "TRNNavigator",
    "VisionFix",
]
