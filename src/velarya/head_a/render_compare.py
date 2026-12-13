"""Photometric alignment of live frame vs rendered reference.

Estimates a sub-pixel translation by normalized cross-correlation, then derives an alignment
covariance from the *curvature* of the correlation peak (a geometry/information quantity),
scaled by the residual — this is the basis for the metric covariance, not a similarity score.
Pure numpy/scipy so it runs on the laptop; a learned matcher (kornia LoFTR) can drop in for
the production geometric stage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AlignResult:
    shift_xy_px: np.ndarray  # (2,) sub-pixel (dx, dy)
    cov_px: np.ndarray  # (2, 2) covariance in pixels^2
    peak_corr: float  # normalized correlation at the peak (confidence input only)
    residual: float  # RMS photometric residual after alignment


def _zncc_surface(live: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Zero-normalized cross-correlation surface via FFT (same-size inputs)."""
    a = live - live.mean()
    b = ref - ref.mean()
    a /= (np.linalg.norm(a) + 1e-12)
    b /= (np.linalg.norm(b) + 1e-12)
    F = np.fft.rfft2(a)
    G = np.fft.rfft2(b)
    corr = np.fft.irfft2(F * np.conj(G), s=live.shape)
    return np.fft.fftshift(corr)


def _subpixel_peak(corr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Locate the peak to sub-pixel via a 2D quadratic fit; return (shift, curvature, peak)."""
    h, w = corr.shape
    cy, cx = np.unravel_index(int(np.argmax(corr)), corr.shape)
    cy = int(np.clip(cy, 1, h - 2))
    cx = int(np.clip(cx, 1, w - 2))
    # parabolic sub-pixel offsets
    def parab(mid, left, right):
        denom = left - 2 * mid + right
        return 0.5 * (left - right) / denom if abs(denom) > 1e-12 else 0.0

    dx = parab(corr[cy, cx], corr[cy, cx - 1], corr[cy, cx + 1])
    dy = parab(corr[cy, cx], corr[cy - 1, cx], corr[cy + 1, cx])
    # peak position relative to image center (zero shift at center after fftshift)
    shift = np.array([(cx + dx) - w // 2, (cy + dy) - h // 2], float)
    # local curvature (second difference) -> sharper peak = tighter localization
    curv_x = -(corr[cy, cx - 1] - 2 * corr[cy, cx] + corr[cy, cx + 1])
    curv_y = -(corr[cy - 1, cx] - 2 * corr[cy, cx] + corr[cy + 1, cx])
    curvature = np.array([max(curv_x, 1e-6), max(curv_y, 1e-6)])
    return shift, curvature, float(corr[cy, cx])


def align_translation(live: np.ndarray, ref: np.ndarray) -> AlignResult:
    """Align ``live`` to ``ref`` (same shape) and return shift + geometric covariance."""
    if live.shape != ref.shape:
        raise ValueError("live and ref must have the same shape")
    corr = _zncc_surface(live.astype(float), ref.astype(float))
    shift, curvature, peak = _subpixel_peak(corr)

    # residual after applying the integer shift (cheap proxy for sub-pixel residual)
    shifted = np.roll(np.roll(ref, int(round(shift[1])), axis=0), int(round(shift[0])), axis=1)
    resid = float(np.sqrt(np.mean((live - shifted) ** 2)))

    # Covariance from peak curvature: Cov ≈ sigma_resid^2 / curvature  (Cramér-Rao-like).
    sigma2 = max(resid, 1e-3) ** 2
    var = sigma2 / curvature
    cov_px = np.diag(var)
    return AlignResult(shift_xy_px=shift, cov_px=cov_px, peak_corr=peak, residual=resid)


def feat_align_shift(live_feat: np.ndarray, ref_feat: np.ndarray, feat_stride_px: float) -> np.ndarray:
    """Coarse translation from multi-channel feature-map ZNCC (appearance-robust).

    ``live_feat``/``ref_feat`` are (Hf, Wf, C) dense feature maps (e.g. from the FM). We sum the
    per-channel ZNCC surfaces (a feature-metric correlation), take the sub-pixel peak, and scale by
    ``feat_stride_px`` (image pixels per feature cell) to return an image-pixel shift.
    """
    a = live_feat - live_feat.mean(axis=(0, 1), keepdims=True)
    b = ref_feat - ref_feat.mean(axis=(0, 1), keepdims=True)
    a /= np.linalg.norm(a, axis=(0, 1), keepdims=True) + 1e-8
    b /= np.linalg.norm(b, axis=(0, 1), keepdims=True) + 1e-8
    fa = np.fft.rfft2(a, axes=(0, 1))
    fb = np.fft.rfft2(b, axes=(0, 1))
    corr = np.fft.fftshift(np.fft.irfft2(fa * np.conj(fb), s=a.shape[:2], axes=(0, 1)).sum(-1))
    shift, _, _ = _subpixel_peak(corr)
    return shift * feat_stride_px


def align_coarse_to_fine(
    live: np.ndarray,
    ref: np.ndarray,
    *,
    live_feat: np.ndarray | None = None,
    ref_feat: np.ndarray | None = None,
    feat_stride_px: float = 1.0,
    gate_px: float = 30.0,
) -> AlignResult:
    """Head A v2: an appearance-robust feature lock *gates* the precise pixel alignment.

    Rationale (validated on real CTX, M=200): pixel-ZNCC is sub-pixel-precise but suffers a
    ~15-20% wrong-peak tail on low-texture/appearance-shifted tiles; feature alignment is coarse but
    rarely catastrophic. We take the pixel fix when it agrees with the feature prior (within
    ``gate_px``) and otherwise fall back to the feature estimate with an **inflated** covariance —
    honest degradation instead of a confident wrong fix. With no features it is exactly
    ``align_translation``.
    """
    pix = align_translation(live, ref)
    if live_feat is None or ref_feat is None:
        return pix
    feat_shift = feat_align_shift(live_feat, ref_feat, feat_stride_px)
    if float(np.linalg.norm(pix.shift_xy_px - feat_shift)) <= gate_px:
        return pix  # pixel agrees with the robust prior -> keep its sub-pixel precision
    # disagreement => reject the pixel peak, fall back to the coarse feature lock with inflated cov
    infl = (feat_stride_px * 0.7) ** 2  # ~feature-cell-scale 1-sigma, isotropic (conservative)
    return AlignResult(
        shift_xy_px=feat_shift,
        cov_px=np.eye(2) * max(infl, float(np.max(np.diag(pix.cov_px)))),
        peak_corr=pix.peak_corr,
        residual=pix.residual,
    )
