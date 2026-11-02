"""Windowed tiling of a (C, H, W) array with bounds + nodata skipping (TRN §16.6).

Operates on an in-memory array (the rasterio read happens upstream at the GDAL boundary), so
this is fully laptop-testable. Returns tile arrays + their bounds in the canonical frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TileSpec:
    tile_id: str
    array: np.ndarray  # (C, tile, tile)
    minx: float
    miny: float
    maxx: float
    maxy: float


def tile_array(
    arr: np.ndarray,
    *,
    transform: tuple[float, float, float, float, float, float],
    tile: int = 512,
    overlap: int = 64,
    nodata_frac_max: float = 0.2,
    base_id: str = "tile",
    nodata=np.nan,
) -> list[TileSpec]:
    """Tile a (C,H,W) array. ``transform`` is affine (a,b,c,d,e,f) mapping (col,row)->(x,y)."""
    if arr.ndim == 2:
        arr = arr[None]
    c, h, w = arr.shape
    a, b, x0, d, e, y0 = transform
    step = tile - overlap
    out: list[TileSpec] = []
    for y in range(0, h - tile + 1, step):
        for x in range(0, w - tile + 1, step):
            win = arr[:, y : y + tile, x : x + tile]
            if np.isnan(nodata):
                frac = float(np.isnan(win).mean())
            else:
                frac = float((win == nodata).mean())
            if frac > nodata_frac_max:
                continue
            minx = a * x + b * y + x0
            miny = d * x + e * y + y0
            maxx = a * (x + tile) + b * (y + tile) + x0
            maxy = d * (x + tile) + e * (y + tile) + y0
            out.append(
                TileSpec(
                    tile_id=f"{base_id}_{y}_{x}",
                    array=win.copy(),
                    minx=min(minx, maxx),
                    miny=min(miny, maxy),
                    maxx=max(minx, maxx),
                    maxy=max(miny, maxy),
                )
            )
    return out
