"""Content-hashed render configuration (``photometry_v001``).

A frozen config pinning every default parameter + tool versions. The frame record references
``render_config_id``; resolving it must reproduce the exact render. Versioning is by content
hash, so a parameter change is a visible new version, never a silent drift. The calibration
loop bumps this to ``photometry_v002`` etc. as it fits parameters to real frames.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from velarya.provenance.hashing import hash_json_obj
from velarya.synth.photometry.hapke import HapkeParams


@dataclass(frozen=True)
class PhotometryConfig:
    config_id: str
    hapke: dict
    tau_total: float
    aerosol_scale_height_m: float
    airlight: tuple[float, ...]
    skylight_coeff: float
    renderer: str
    tool_versions: dict = field(default_factory=dict)

    def content_hash(self) -> str:
        return hash_json_obj(asdict(self))


def photometry_v001() -> PhotometryConfig:
    """The seeded, pre-calibration default config."""
    return PhotometryConfig(
        config_id="photometry_v001",
        hapke=asdict(HapkeParams()),
        tau_total=0.7,
        aerosol_scale_height_m=11000.0,
        airlight=(0.14, 0.09, 0.06),
        skylight_coeff=0.05,
        renderer="MARTIAN+hapke_v1",
        tool_versions={"blender": "4.x", "martian": "jpl", "hapke": "v1"},
    )
