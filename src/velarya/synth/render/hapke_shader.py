"""Blender OSL Hapke BRDF shader + a Python parity reference.

The Stage-B render must use Hapke, not Blender's Principled BSDF. This module holds the OSL
shader source that runs inside Blender AND a line-by-line Python mirror of that source. A
parity test asserts the mirror matches :func:`velarya.synth.photometry.hapke.hapke_reflectance`
to tolerance — so the shader math is proven on the laptop and the actual Blender render (on
cloud/Spark) becomes a one-shot formality rather than a source of surprises.

The mirror is the contract: if you change the OSL string, update the mirror and the parity
test must stay green (this is exactly what round-trip gate v2 verifies against real Blender).
"""

from __future__ import annotations

import numpy as np

# OSL closure. `w` is the per-pixel single-scattering albedo (from the Stage-A albedo texture);
# `mu0`,`mu` are cos(incidence)/cos(emission) from the surface normal vs light/view; `g_deg` is
# the phase angle. Must reproduce photometry.hapke.hapke_reflectance exactly.
OSL_HAPKE_SRC = r"""
shader hapke_reflectance(
    float w = 0.55,
    float mu0 = 0.7,
    float mu = 1.0,
    float g_deg = 40.0,
    float xi = -0.3,
    float B0 = 1.0,
    float h = 0.06,
    output float R = 0.0)
{
    float PI = 3.14159265358979;
    float g = radians(g_deg);
    float cosg = cos(g);
    // Henyey-Greenstein single-particle phase function
    float P = (1.0 - xi*xi) / pow(1.0 + 2.0*xi*cosg + xi*xi, 1.5);
    // shadow-hiding opposition surge
    float B = B0 / (1.0 + (1.0/h) * tan(g/2.0));
    // Chandrasekhar H-function (approximate)
    float g0 = sqrt(max(1.0 - w, 0.0));
    float Hmu0 = (1.0 + 2.0*mu0) / (1.0 + 2.0*mu0*g0);
    float Hmu  = (1.0 + 2.0*mu)  / (1.0 + 2.0*mu*g0);
    float denom = max(mu0 + mu, 1e-3);
    float r = (w / (4.0*PI)) * (mu0/denom) * ((1.0 + B)*P + Hmu0*Hmu - 1.0);
    R = max(r, 0.0);
}
"""


def hapke_osl_reference(
    w: np.ndarray | float,
    mu0: np.ndarray,
    mu: np.ndarray,
    g_deg: float | np.ndarray,
    *,
    xi: float = -0.3,
    B0: float = 1.0,
    h: float = 0.06,
) -> np.ndarray:
    """Python mirror of OSL_HAPKE_SRC — must match the OSL closure line for line."""
    PI = np.pi
    g = np.deg2rad(np.asarray(g_deg, float))
    cosg = np.cos(g)
    P = (1.0 - xi * xi) / np.power(1.0 + 2.0 * xi * cosg + xi * xi, 1.5)
    B = B0 / (1.0 + (1.0 / h) * np.tan(g / 2.0))
    g0 = np.sqrt(np.clip(1.0 - np.asarray(w, float), 0.0, None))
    Hmu0 = (1.0 + 2.0 * mu0) / (1.0 + 2.0 * mu0 * g0)
    Hmu = (1.0 + 2.0 * mu) / (1.0 + 2.0 * mu * g0)
    denom = np.clip(mu0 + mu, 1e-3, None)
    r = (np.asarray(w, float) / (4.0 * PI)) * (mu0 / denom) * ((1.0 + B) * P + Hmu0 * Hmu - 1.0)
    return np.clip(r, 0.0, None)
