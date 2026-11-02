"""Stage A — photometric normalization (albedo recovery), companion spec §3.

From the ortho radiance factor I/F and the acquisition geometry, recover an
illumination-independent surface albedo, masking cast-shadow / grazing / nodata pixels where
no albedo information exists. Output drapes onto the renderer in Stage B — never the raw
ortho. Inpainting is a deliberately deferred render-time hook, so invented shadow detail
never enters supervision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from velarya.synth.geometry.dtm_geometry import illum_geometry, surface_normals
from velarya.synth.geometry.raycast import cast_shadow_mask
from velarya.synth.photometry.hapke import HapkeParams
from velarya.synth.photometry.hapke_inverse import (
    albedo_lambert,
    albedo_lommel_seeliger,
    invert_hapke_w,
)


@dataclass
class AcqGeometry:
    """Acquisition geometry (from SPICE in production): sun + view directions."""

    sun_dir: np.ndarray  # (3,) east, north, up
    view_dir: np.ndarray  # (3,) typically near-nadir for HiRISE


@dataclass
class AlbedoProduct:
    w: np.ndarray  # recovered albedo (NaN where invalid)
    valid_mask: np.ndarray  # bool: False where shadowed/grazing/nodata
    method: str
    residual: np.ndarray | None = None


def recover_albedo(
    IF: np.ndarray,
    dem: np.ndarray,
    gsd_m: float,
    acq: AcqGeometry,
    *,
    tier: str = "hapke",
    priors: HapkeParams | None = None,
    mu0_min: float = 1e-2,
) -> AlbedoProduct:
    """Recover albedo at the given tier. Cast-shadow masking is mandatory."""
    priors = priors or HapkeParams()
    normals = surface_normals(dem, gsd_m)
    geom = illum_geometry(normals, acq.sun_dir, acq.view_dir)

    shadow = cast_shadow_mask(dem, gsd_m, acq.sun_dir)
    grazing = geom.mu0 < mu0_min
    nodata = ~np.isfinite(IF)
    invalid = shadow | grazing | nodata
    valid = ~invalid

    residual = None
    if tier == "lambert":
        w = albedo_lambert(IF, geom.mu0)
    elif tier == "lommel_seeliger":
        w = albedo_lommel_seeliger(IF, geom.mu0, geom.mu)
    elif tier == "hapke":
        w, residual = invert_hapke_w(
            IF,
            geom.mu0,
            geom.mu,
            geom.phase_deg,
            xi=priors.xi,
            B0=priors.B0,
            h=priors.h,
            mu0_min=mu0_min,
        )
    else:
        raise ValueError(f"unknown albedo tier: {tier!r}")

    w = np.where(valid, w, np.nan)
    if residual is not None:
        residual = np.where(valid, residual, np.nan)
    return AlbedoProduct(w=w, valid_mask=valid, method=tier, residual=residual)
