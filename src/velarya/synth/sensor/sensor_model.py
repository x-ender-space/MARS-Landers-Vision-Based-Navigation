"""Stage D orchestration — radiometry + noise + blur + plume + quantize + compression.

All randomness flows from ``seed`` so a frame is exactly reproducible from its record. JPEG
compression uses OpenCV when available (Spark) and is skipped on the laptop (cv2 is not in
the dev extras); everything else is numpy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from velarya.synth.sensor.blur import motion_blur, rolling_shutter, rotational_blur
from velarya.synth.sensor.plume import apply_plume


@dataclass(frozen=True)
class SensorParams:
    gain: float = 1.0
    read_noise: float = 2.0
    full_well: float = 20000.0
    bit_depth: int = 8
    vignette: float = 0.15
    jpeg_quality: int = 85
    motion_blur_px: float = 0.0
    motion_blur_angle_deg: float = 0.0
    rot_blur_deg: float = 0.0
    rolling_shutter_px: float = 0.0
    plume_density: float = 0.0


def _vignette(signal: np.ndarray, strength: float) -> np.ndarray:
    h, w = signal.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    falloff = 1 - strength * r**2
    return signal * (falloff[..., None] if signal.ndim == 3 else falloff)


def _maybe_jpeg(img8: np.ndarray, quality: int) -> np.ndarray:
    try:  # pragma: no cover - cv2 only on Spark
        import cv2

        ok, buf = cv2.imencode(".jpg", img8, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    except Exception:
        pass
    return img8  # laptop: skip compression proxy


def render_sensor(
    radiance: np.ndarray,
    sensor: SensorParams | None = None,
    *,
    seed: int = 0,
    apply_jpeg: bool = False,
) -> np.ndarray:
    """At-aperture radiance -> final quantized frame (uint8/uint16)."""
    sensor = sensor or SensorParams()
    rng = np.random.default_rng(seed)
    signal = np.clip(radiance * sensor.gain * sensor.full_well, 0, sensor.full_well)
    signal = _vignette(signal, sensor.vignette)

    # shot (Poisson) + read (Gaussian) noise, in electrons
    electrons = rng.poisson(np.clip(signal, 0, None)) + rng.normal(
        0, sensor.read_noise, signal.shape
    )
    dn = np.clip(electrons / sensor.full_well, 0, 1)

    # blur chain (translational + rotational + rolling shutter)
    dn = motion_blur(dn, sensor.motion_blur_px, sensor.motion_blur_angle_deg)
    dn = rotational_blur(dn, sensor.rot_blur_deg)
    dn = rolling_shutter(dn, sensor.rolling_shutter_px)

    # plume / brownout
    dn = apply_plume(dn, sensor.plume_density, seed=seed)

    # quantize
    levels = 2**sensor.bit_depth - 1
    dn = np.round(np.clip(dn, 0, 1) * levels) / levels
    dtype = np.uint8 if sensor.bit_depth <= 8 else np.uint16
    img = (dn * levels).astype(dtype)

    if apply_jpeg:
        img = _maybe_jpeg(img, sensor.jpeg_quality)
    return img
