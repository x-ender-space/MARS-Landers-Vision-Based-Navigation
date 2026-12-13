"""Descent-camera instrument specs (CONFIRM against PDS SIS/labels at build time).

LCAM (Perseverance LVS): grayscale 1024x1024 (2x2 summed from 2592x2048), ~90x90 deg FOV,
~150 us exposure, downward, parachute descent — the nav-relevant footage.
MARDI (Curiosity): color (Bayer), ~4 fps descent — style/noise modeling + separate Gale demo.

These are flagged placeholders. Pull focal length, exact FOV, distortion, frame rate,
exposure, and compression from the instrument kernels/labels; do not trust these for flight.
"""

from __future__ import annotations

from velarya.synth.sensor.projection import CameraSpec

# Approximate values — TODO(confirm-from-PDS): replace with label-derived intrinsics.
_LCAM_FOV_DEG = 90.0
_LCAM_SIZE = 1024


def lcam_spec() -> CameraSpec:
    import math

    # focal in px from FOV: f = (size/2) / tan(fov/2)
    f = (_LCAM_SIZE / 2) / math.tan(math.radians(_LCAM_FOV_DEG / 2))
    return CameraSpec(
        focal_px=f,
        principal_pt=(_LCAM_SIZE / 2, _LCAM_SIZE / 2),
        fov_deg=_LCAM_FOV_DEG,
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0),  # TODO(confirm-from-PDS)
        detector="panchromatic",
        exposure_us=150.0,
        rolling_shutter_us=None,
    )


def mardi_spec() -> CameraSpec:
    import math

    size = 1600
    fov = 70.0
    f = (size / 2) / math.tan(math.radians(fov / 2))
    return CameraSpec(
        focal_px=f,
        principal_pt=(size / 2, size / 2),
        fov_deg=fov,
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0),  # TODO(confirm-from-PDS)
        detector="bayer",
        exposure_us=1000.0,
    )
