"""Signed reproducible releases + the per-site regression gate (TRN §8.6, §9, §8.4).

A release bundle = FM ckpt + distilled flight heads + map manifest + Σ_reg + eval report +
provenance graph + frozen configs + env locks, content-hashed to a Merkle root and signed. A
new model ships only if it regresses no prior landed site (monotone evidence as n grows).
"""

from velarya.release.bundle import ReleaseBundle, assemble_release, verify_release
from velarya.release.regression import RegressionResult, RegressionSite, RegressionSuite

__all__ = [
    "ReleaseBundle",
    "assemble_release",
    "verify_release",
    "RegressionSite",
    "RegressionResult",
    "RegressionSuite",
]
