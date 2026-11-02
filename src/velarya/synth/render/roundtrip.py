"""The round-trip test — the first gate of the photometry pipeline (companion spec §12).

Invert a real (or synthetic) ortho to albedo, re-render at the *original* acquisition
geometry, and confirm the input is recovered on valid (non-shadow) pixels. If this round
trip is not tight, forward renders at new geometries are not trustworthy and nothing
downstream is either.

- v1 with ``FakeRenderer`` (laptop): analytic Hapke -> pixel-exact -> validates plumbing.
- v2 with ``BlenderRenderer`` (Spark): validates OSL shader fidelity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from velarya.synth.photometry.albedo import AcqGeometry, recover_albedo
from velarya.synth.photometry.hapke import HapkeParams
from velarya.synth.render.renderer import FakeRenderer, OrbitalRenderer, RenderTarget


@dataclass
class RoundTripReport:
    psnr_db: float
    max_residual: float
    valid_fraction: float
    passed: bool


def _psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray, data_range: float) -> float:
    diff = (a - b)[mask]
    if diff.size == 0:
        return float("inf")
    mse = float(np.mean(diff**2))
    if mse <= 1e-20:
        return float("inf")
    return float(10.0 * np.log10(data_range**2 / mse))


def roundtrip_test(
    IF: np.ndarray,
    dem: np.ndarray,
    gsd_m: float,
    acq: AcqGeometry,
    *,
    priors: HapkeParams | None = None,
    renderer: OrbitalRenderer | None = None,
    tol_psnr_db: float = 30.0,
) -> RoundTripReport:
    priors = priors or HapkeParams()
    renderer = renderer or FakeRenderer()

    # 1. recover albedo at the acquisition geometry
    prod = recover_albedo(IF, dem, gsd_m, acq, tier="hapke", priors=priors)

    # 2. re-render at the SAME geometry
    target = RenderTarget(sun_dir=acq.sun_dir, view_dir=acq.view_dir, hapke=priors)
    # drape recovered albedo; invalid pixels get a neutral value (excluded from the metric)
    albedo = np.where(prod.valid_mask, prod.w, 0.0)
    view = renderer.render(dem, albedo, gsd_m, target)

    # 3. compare on valid pixels only (exclude shadows)
    mask = prod.valid_mask & np.isfinite(IF)
    data_range = float(np.nanmax(IF[mask])) if mask.any() else 1.0
    psnr = _psnr(IF, view.radiance, mask, max(data_range, 1e-6))
    max_res = float(np.max(np.abs((IF - view.radiance)[mask]))) if mask.any() else 0.0

    return RoundTripReport(
        psnr_db=psnr,
        max_residual=max_res,
        valid_fraction=float(mask.mean()),
        passed=psnr >= tol_psnr_db,
    )
