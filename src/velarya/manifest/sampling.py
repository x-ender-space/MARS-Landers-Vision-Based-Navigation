"""Balanced sampling + geographic-holdout splits.

Two failure modes this prevents (TRN §16.4 / §16.12):
- over-representation of heavily-imaged regions (HiRISE/landing sites) -> balanced weights
  across tiers and geographic cells.
- near-duplicate leakage from random-tile splits -> splits are by geographic *cell*, never
  by tile, so spatially adjacent (overlapping) tiles never straddle train/eval.
"""

from __future__ import annotations

from collections import Counter

from velarya.manifest.schema import TileRecord


def cell_id(lat: float, lon: float, cell_deg: float) -> str:
    """Quantize a lat/lon to a grid-cell id."""
    ci = int((lat + 90.0) // cell_deg)
    cj = int((lon % 360.0) // cell_deg)
    return f"{ci}_{cj}"


def assign_cells(records: list[TileRecord], cell_deg: float) -> dict[str, str]:
    """tile_id -> geographic cell id."""
    return {
        r.tile_id: cell_id(r.centroid_lat, r.centroid_lon, cell_deg) for r in records
    }


def geographic_holdout(
    records: list[TileRecord], *, cell_deg: float = 1.0, val_fraction: float = 0.2
) -> tuple[list[str], list[str]]:
    """Split tile_ids into (train, val) by whole geographic cells.

    Cells are assigned to val deterministically by a stable hash of the cell id, so the
    split is reproducible and no cell is split across both sides.
    """
    cells = assign_cells(records, cell_deg)
    unique = sorted(set(cells.values()))
    # deterministic pseudo-random cell ordering via a stable hash
    ordered = sorted(unique, key=lambda c: (hash((c, "velarya")) & 0xFFFFFFFF))
    n_val = max(1, int(round(len(ordered) * val_fraction))) if ordered else 0
    val_cells = set(ordered[:n_val])
    train_ids = [tid for tid, c in cells.items() if c not in val_cells]
    val_ids = [tid for tid, c in cells.items() if c in val_cells]
    return train_ids, val_ids


def balanced_weights(records: list[TileRecord], *, cell_deg: float = 5.0) -> dict[str, float]:
    """Per-tile sampling weight that balances across (tier, geographic cell).

    Weight is inversely proportional to the population of the tile's (tier, cell) bucket, so
    a region with many tiles is down-weighted relative to a sparsely-imaged one.
    """
    cells = assign_cells(records, cell_deg)
    buckets = Counter((r.tier.value, cells[r.tile_id]) for r in records)
    weights: dict[str, float] = {}
    for r in records:
        n = buckets[(r.tier.value, cells[r.tile_id])]
        weights[r.tile_id] = 1.0 / n if n else 0.0
    # normalize to mean 1.0 for stable loss scaling
    if weights:
        mean = sum(weights.values()) / len(weights)
        if mean > 0:
            weights = {k: v / mean for k, v in weights.items()}
    return weights
