from __future__ import annotations

import numpy as np

from velarya.manifest.builder import (
    build_manifest,
    manifest_content_hash,
    read_manifest,
    write_manifest,
)
from velarya.manifest.sampling import balanced_weights, geographic_holdout
from velarya.manifest.schema import AuxTargets, Tier, TileRecord


def _rec(i: int, lat: float, lon: float, tier: Tier = Tier.GLOBAL) -> TileRecord:
    return TileRecord(
        tile_id=f"T{i:04d}",
        source_product_id="CTX_X",
        sensor="CTX",
        tier=tier,
        gsd=5.0,
        band_set="pan",
        band_ids=[0],
        minx=lon,
        miny=lat,
        maxx=lon + 0.1,
        maxy=lat + 0.1,
        centroid_lat=lat,
        centroid_lon=lon,
        shard_uri="shards/000.tar",
        key_in_shard=f"T{i:04d}",
        norm_stats={"0": {"median": 0.1, "mad": 0.05, "p2": 0.0, "p98": 0.3}},
        aux=AuxTargets(thermal_inertia=200.0, has_mineral_label=False),
        license="NASA public domain",
    )


def _corpus(n: int = 40) -> list[TileRecord]:
    g = np.random.default_rng(0)
    recs = []
    for i in range(n):
        lat = float(g.uniform(-60, 60))
        lon = float(g.uniform(0, 360))
        recs.append(_rec(i, lat, lon))
    return recs


def test_build_stamps_content_hash():
    m = build_manifest(_corpus(5))
    assert all(r.content_hash for r in m.records)


def test_manifest_parquet_roundtrip_and_stable_hash(tmp_path):
    m = build_manifest(_corpus(12))
    path = tmp_path / "manifest.parquet"
    h1 = write_manifest(m, path)
    back = read_manifest(path)
    assert len(back.records) == 12
    # nested fields survive the round trip
    r0 = back.records[0]
    assert r0.band_ids == [0]
    assert r0.norm_stats["0"]["median"] == 0.1
    assert r0.aux.thermal_inertia == 200.0
    # hash is stable across the round trip (Step-2 exit gate)
    assert manifest_content_hash(back) == h1


def test_geographic_holdout_no_cell_leak():
    recs = _corpus(60)
    train, val = geographic_holdout(recs, cell_deg=10.0, val_fraction=0.25)
    assert set(train).isdisjoint(val)
    assert len(train) + len(val) == 60
    # the same tile never appears on both sides; cells are disjoint by construction
    from velarya.manifest.sampling import assign_cells

    cells = assign_cells(recs, 10.0)
    train_cells = {cells[t] for t in train}
    val_cells = {cells[t] for t in val}
    assert train_cells.isdisjoint(val_cells)


def test_balanced_weights_downweight_dense_region():
    # 30 tiles clustered in one spot + 1 isolated tile
    recs = [_rec(i, 10.0, 10.0) for i in range(30)] + [_rec(99, -50.0, 300.0)]
    w = balanced_weights(recs, cell_deg=5.0)
    assert w["T0099"] > w["T0000"]  # isolated tile up-weighted
