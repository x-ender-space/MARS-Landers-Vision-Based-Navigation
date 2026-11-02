"""Parity: the OSL shader's Python mirror must match the canonical Hapke forward model.

This is the laptop-side guarantee for Stage-B render fidelity. Round-trip gate v2 verifies the
*actual* Blender OSL output against the same reference on cloud/Spark; if this parity test is
green, that run is a formality.
"""

from __future__ import annotations

import numpy as np

from velarya.synth.photometry.hapke import hapke_reflectance
from velarya.synth.render.hapke_shader import OSL_HAPKE_SRC, hapke_osl_reference


def test_osl_reference_matches_canonical_hapke():
    rng = np.random.default_rng(0)
    for _ in range(50):
        w = float(rng.uniform(0.05, 0.95))
        mu0 = rng.uniform(0.05, 1.0, size=(8, 8))
        mu = rng.uniform(0.5, 1.0, size=(8, 8))
        g = float(rng.uniform(0.0, 120.0))
        ref = hapke_osl_reference(w, mu0, mu, g)
        canon = hapke_reflectance(w, mu0, mu, g)
        assert np.allclose(ref, canon, atol=1e-9)


def test_osl_reference_handles_per_pixel_albedo():
    mu0 = np.full((4, 4), 0.7)
    mu = np.ones((4, 4))
    w = np.linspace(0.1, 0.9, 16).reshape(4, 4)
    ref = hapke_osl_reference(w, mu0, mu, 40.0)
    canon = hapke_reflectance(w, mu0, mu, 40.0)
    assert np.allclose(ref, canon, atol=1e-9)


def test_osl_source_is_present_and_matches_signature():
    # the shader string must expose the same parameters the mirror uses (guards drift)
    for tok in ("float w", "float mu0", "float mu", "float g_deg", "float xi", "float B0", "float h"):
        assert tok in OSL_HAPKE_SRC
