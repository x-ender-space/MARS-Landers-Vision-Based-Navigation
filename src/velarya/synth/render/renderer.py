"""Renderer protocol + the analytic FakeRenderer.

The FakeRenderer renders radiance by evaluating the *same* Hapke forward model the inversion
uses, plus honest cast shadows at the target sun. So inverting an ortho to albedo and
re-rendering at the original geometry recovers the input on valid pixels — that is what makes
the round-trip gate pixel-exact for plumbing validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from velarya.synth.geometry.dtm_geometry import illum_geometry, surface_normals
from velarya.synth.geometry.raycast import cast_shadow_mask
from velarya.synth.photometry.hapke import HapkeParams, hapke_reflectance


@dataclass
class RenderTarget:
    """Target render geometry (sun + view) + the BRDF parameters."""

    sun_dir: np.ndarray
    view_dir: np.ndarray
    hapke: HapkeParams = field(default_factory=HapkeParams)


@dataclass
class RenderedView:
    radiance: np.ndarray  # linear radiance at the target geometry (H, W)
    shadow_mask: np.ndarray  # bool, True where cast-shadowed at the target sun


@runtime_checkable
class OrbitalRenderer(Protocol):
    """Render radiance from DTM + albedo at a target geometry."""

    def render(
        self, dem: np.ndarray, albedo_w: np.ndarray, gsd_m: float, target: RenderTarget
    ) -> RenderedView: ...


class FakeRenderer:
    """Analytic-Hapke renderer (laptop). No Blender; pixel-exact with the inversion."""

    def render(
        self, dem: np.ndarray, albedo_w: np.ndarray, gsd_m: float, target: RenderTarget
    ) -> RenderedView:
        normals = surface_normals(dem, gsd_m)
        geom = illum_geometry(normals, target.sun_dir, target.view_dir)
        shadow = cast_shadow_mask(dem, gsd_m, target.sun_dir)
        rad = hapke_reflectance(
            albedo_w,
            geom.mu0,
            geom.mu,
            geom.phase_deg,
            xi=target.hapke.xi,
            B0=target.hapke.B0,
            h=target.hapke.h,
        )
        rad = np.where(shadow, 0.0, rad)
        return RenderedView(radiance=rad, shadow_mask=shadow)
