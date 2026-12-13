"""Build / read / write the tile manifest as Parquet.

Nested fields (band_ids, norm_stats, aux) are stored as JSON strings so the Parquet stays a
flat, queryable table while round-tripping losslessly. Each record carries a content hash;
the whole manifest has a stable hash usable as a dataset version.
"""

from __future__ import annotations

import json
from pathlib import Path

from velarya.manifest.schema import ManifestSchema, TileRecord
from velarya.provenance.hashing import hash_json_obj

# Fields stored as JSON strings in the Parquet table.
_JSON_COLS = ("band_ids", "norm_stats", "aux")


def record_content_hash(rec: TileRecord) -> str:
    """Hash of a record's content, excluding the hash field itself."""
    d = rec.model_dump(mode="json")
    d.pop("content_hash", None)
    return hash_json_obj(d)


def build_manifest(records: list[TileRecord]) -> ManifestSchema:
    """Stamp each record with its content hash and wrap in a manifest envelope."""
    stamped: list[TileRecord] = []
    for rec in records:
        rec = rec.model_copy(update={"content_hash": record_content_hash(rec)})
        stamped.append(rec)
    return ManifestSchema(records=stamped)


def manifest_content_hash(manifest: ManifestSchema) -> str:
    """Stable hash over the ordered record hashes + header (a dataset version id)."""
    record_hashes = [r.content_hash or record_content_hash(r) for r in manifest.records]
    return hash_json_obj(
        {
            "schema_version": manifest.schema_version,
            "frame_hash": manifest.frame_hash,
            "records": record_hashes,
        }
    )


def write_manifest(manifest: ManifestSchema, path: str | Path) -> str:
    """Write the manifest to Parquet; returns the manifest content hash."""
    import pandas as pd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for rec in manifest.records:
        d = rec.model_dump(mode="json")
        for col in _JSON_COLS:
            d[col] = json.dumps(d[col], sort_keys=True)
        rows.append(d)
    df = pd.DataFrame(rows)
    # carry the header as Parquet metadata-bearing columns (constant across rows)
    df.attrs["schema_version"] = manifest.schema_version
    df.attrs["frame_hash"] = manifest.frame_hash
    df.to_parquet(path, index=False)
    return manifest_content_hash(manifest)


def read_manifest(path: str | Path) -> ManifestSchema:
    """Read a Parquet manifest back into the validated schema."""
    import pandas as pd

    df = pd.read_parquet(path)
    records: list[TileRecord] = []
    for _, row in df.iterrows():
        d = row.to_dict()
        for col in _JSON_COLS:
            d[col] = json.loads(d[col])
        records.append(TileRecord.model_validate(d))
    return ManifestSchema(records=records)
