"""Content hashing + provenance capture — the spine of reproducible, signed releases.

Every artifact (source product, tile set, shard, manifest, index, checkpoint, render
config, eval report) gets a content hash; every processing step records its inputs,
outputs, tool versions, and config so a release can be re-derived and verified
(TRN §8.6 / §9).
"""

from velarya.provenance.hashing import (
    hash_bytes,
    hash_file,
    hash_json_obj,
    merkle_root,
)
from velarya.provenance.record import ProvenanceRecord, StepRecord

__all__ = [
    "hash_bytes",
    "hash_file",
    "hash_json_obj",
    "merkle_root",
    "ProvenanceRecord",
    "StepRecord",
]
