"""Instrument specs from PDS/SIS labels + kernels (companion spec §6).

Camera intrinsics, FOV, distortion, exposure, and frame timing are pulled from the
authoritative instrument SIS/PDS labels at build time — never hardcoded from memory. The
values below are documented placeholders to be confirmed against the labels on Spark; the
single source of confirmed values lives in ``data/instruments/`` once ingested.
"""

from velarya.synth.kernels.instruments import lcam_spec, mardi_spec

__all__ = ["lcam_spec", "mardi_spec"]
