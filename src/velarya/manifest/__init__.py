"""Tile manifest: the queryable index of the training corpus.

Pydantic-v2 schemas serialized to Parquet (columnar, so sampling/stratification queries are
cheap). Each record pins the canonical frame, the frozen per-band norm stats (so inference
normalization is bit-identical), the aux-target join (THEMIS global / CRISM masked), the
registration-covariance cell link, the per-product license, and content hashes.
"""

from velarya.manifest.builder import build_manifest, read_manifest, write_manifest
from velarya.manifest.schema import AuxTargets, ManifestSchema, TileRecord

__all__ = [
    "AuxTargets",
    "ManifestSchema",
    "TileRecord",
    "build_manifest",
    "read_manifest",
    "write_manifest",
]
