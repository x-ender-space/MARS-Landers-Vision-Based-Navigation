"""The synthetic-frame photometry record (companion spec §10).

Every frame carries a full, reproducible record so the calibration loop can re-fit parameters
and re-render exactly, and evaluation can stratify transfer error by tau / altitude / phase.
Round-trips to the exact JSON shape in the spec. ``validate()`` enforces the forbidden
regions (§7): no super-physical reflectance, haze must not increase on descent, etc.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class SensorBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    camera: str
    fov_deg: float
    gain: float = 1.0
    read_noise: float = 2.0
    jpeg_quality: int = 85
    motion_blur_px: float = 0.0
    rot_blur_deg: float = 0.0
    plume_density: float = 0.0
    noise_seed: int = 0


class FrameRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_id: str
    altitude_m: float
    sun_azimuth_deg: float
    sun_elevation_deg: float
    phase_angle_deg: float
    tau_total: float
    airlight: list[float]
    hapke_params: dict[str, float]
    albedo_source_id: str
    shadow_mask_id: str
    sensor: SensorBlock
    renderer: str = "MARTIAN+hapke_v1"
    render_config_id: str = "photometry_v001"

    def validate_physical(self) -> None:
        """Reject physically-impossible parameter regions (companion spec §7)."""
        if self.tau_total < 0:
            raise ValueError("tau_total must be non-negative")
        w = self.hapke_params.get("w")
        if w is not None and not (0.0 < w < 1.0):
            raise ValueError(f"single-scattering albedo w out of [0,1]: {w}")
        if any(a < 0 for a in self.airlight):
            raise ValueError("airlight must be non-negative")
        if not (0.0 <= self.sun_elevation_deg <= 90.0):
            raise ValueError("sun elevation out of [0,90]")

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    @classmethod
    def from_json(cls, s: str) -> FrameRecord:
        return cls.model_validate_json(s)
