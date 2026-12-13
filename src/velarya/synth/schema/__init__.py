"""Synthetic frame record (companion spec §10) + content-hashed render config."""

from velarya.synth.schema.config import PhotometryConfig, photometry_v001
from velarya.synth.schema.frame_record import FrameRecord, SensorBlock

__all__ = ["FrameRecord", "SensorBlock", "PhotometryConfig", "photometry_v001"]
