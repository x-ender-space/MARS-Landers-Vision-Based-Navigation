"""Stage D — camera + sensor model (companion spec §6).

Converts at-aperture radiance into an image that looks like the real descent camera output:
projection/distortion (from instrument kernels), radiometry (gain, vignette, shot/read
noise, quantization), motion + rotational blur + rolling shutter, plume/brownout, and
panchromatic vs Bayer. Naive pipelines add only Gaussian noise; this bridges the gap.
"""

from velarya.synth.sensor.projection import CameraSpec, apply_distortion
from velarya.synth.sensor.sensor_model import SensorParams, render_sensor

__all__ = ["CameraSpec", "apply_distortion", "SensorParams", "render_sensor"]
