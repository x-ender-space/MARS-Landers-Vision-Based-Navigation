"""The ONLY rasterio/GDAL boundary in the program.

Everything downstream works on the plain-numpy :class:`Raster` contract, so the photometry
pipeline is fully laptop-testable without GDAL (which lives in the Spark conda env). The
``read_raster``/``write_raster`` functions import rasterio lazily.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Raster:
    """A georeferenced array. ``transform`` is a 6-tuple affine (a,b,c,d,e,f)."""

    data: np.ndarray  # (H, W) or (H, W, B)
    transform: tuple[float, float, float, float, float, float]
    crs: str
    nodata: float | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape


def read_raster(path: str) -> Raster:  # pragma: no cover - Spark only (needs GDAL)
    import rasterio

    with rasterio.open(path) as src:
        data = src.read()
        data = data[0] if data.shape[0] == 1 else np.moveaxis(data, 0, -1)
        t = src.transform
        return Raster(
            data=data.astype(np.float32),
            transform=(t.a, t.b, t.c, t.d, t.e, t.f),
            crs=str(src.crs),
            nodata=src.nodata,
        )


def write_raster(r: Raster, path: str, *, compress: str = "DEFLATE") -> None:  # pragma: no cover
    import rasterio
    from rasterio.transform import Affine

    data = r.data if r.data.ndim == 3 else r.data[..., None]
    bands = data.shape[-1]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=bands,
        dtype="float32",
        crs=r.crs,
        transform=Affine(*r.transform),
        nodata=r.nodata,
        compress=compress,
    ) as dst:
        for b in range(bands):
            dst.write(data[..., b].astype(np.float32), b + 1)


def coregister_check(a: Raster, b: Raster, tol_px: float = 0.5) -> bool:
    """Cheap sanity check that two rasters share grid + transform within tolerance."""
    if a.data.shape[:2] != b.data.shape[:2]:
        return False
    return max(abs(x - y) for x, y in zip(a.transform, b.transform, strict=True)) <= tol_px
