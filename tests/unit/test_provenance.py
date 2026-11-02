from __future__ import annotations

from velarya.provenance.hashing import (
    hash_bytes,
    hash_file,
    hash_json_obj,
    merkle_root,
)
from velarya.provenance.record import ProvenanceRecord, StepRecord


def test_hash_bytes_deterministic_and_prefixed():
    h = hash_bytes(b"velarya")
    assert h == hash_bytes(b"velarya")
    assert hash_bytes(b"velarya") != hash_bytes(b"velaryb")
    assert ":" in h  # algo-prefixed


def test_hash_json_is_key_order_invariant():
    assert hash_json_obj({"a": 1, "b": 2}) == hash_json_obj({"b": 2, "a": 1})


def test_merkle_root_changes_with_any_chunk():
    base = [hash_bytes(b"0"), hash_bytes(b"1"), hash_bytes(b"2")]
    r1 = merkle_root(base)
    base2 = list(base)
    base2[1] = hash_bytes(b"x")
    assert merkle_root(base2) != r1


def test_hash_file_small_and_multichunk(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"hello world")
    assert hash_file(p) == hash_file(p)

    big = tmp_path / "big.bin"
    big.write_bytes(b"\x00" * (3 * (1 << 20) + 17))  # > 1 chunk
    h_big = hash_file(big, chunk=1 << 20)
    assert h_big == hash_file(big, chunk=1 << 20)


def test_step_and_provenance_record_hash_stable():
    s = StepRecord(
        step="tile",
        inputs={"ortho": hash_bytes(b"o")},
        outputs={"tiles": hash_bytes(b"t")},
        tool_versions={"gdal": "3.6"},
        timestamp_utc="2026-06-05T00:00:00Z",
    )
    assert s.content_hash() == s.content_hash()
    prov = ProvenanceRecord()
    prov.add(s)
    assert prov.root_hash() == ProvenanceRecord(steps=[s]).root_hash()
