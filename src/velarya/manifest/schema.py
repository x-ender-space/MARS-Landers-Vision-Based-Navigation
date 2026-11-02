"""Pydantic-v2 manifest schemas."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from velarya.common.frames import FRAME_HASH

MANIFEST_SCHEMA_VERSION = 1


class Tier(str, Enum):
    GLOBAL = "global"  # CTX ~5 m
    MID = "mid"  # HRSC ~12-50 m
    LOCAL = "local"  # HiRISE ~0.25-0.5 m


class AuxTargets(BaseModel):
    """Privileged-information targets joined by spatial lookup (TRN §16.8).

    THEMIS thermal inertia is global (always populated); CRISM/OMEGA mineral class is sparse
    (``has_mineral_label`` gates the masked loss). Never fabricated over unobserved terrain.
    """

    model_config = ConfigDict(extra="forbid")

    thermal_inertia: float | None = None
    mineral_class: int | None = None
    has_mineral_label: bool = False


class TileRecord(BaseModel):
    """One tile in the corpus."""

    model_config = ConfigDict(extra="forbid")

    tile_id: str
    source_product_id: str
    sensor: str
    tier: Tier
    gsd: float
    band_set: str
    band_ids: list[int]
    frame_hash: str = FRAME_HASH

    # bounds in the canonical frame
    minx: float
    miny: float
    maxx: float
    maxy: float
    centroid_lat: float
    centroid_lon: float

    # where the pixels live
    shard_uri: str
    key_in_shard: str

    # frozen robust normalization, per band: {"median","mad","p2","p98"}
    norm_stats: dict[str, dict[str, float]] = Field(default_factory=dict)

    aux: AuxTargets = Field(default_factory=AuxTargets)
    reg_cov_cell_id: str | None = None  # link to the Σ_reg grid (Phase-0 geodesy)

    license: str = "unknown"
    provenance_hash: str | None = None
    content_hash: str | None = None


class ManifestSchema(BaseModel):
    """Top-level manifest envelope (header + records)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = MANIFEST_SCHEMA_VERSION
    frame_hash: str = FRAME_HASH
    records: list[TileRecord] = Field(default_factory=list)
