"""DTM geometry, ray-cast shadows, and the single rasterio/GDAL boundary."""

from velarya.synth.geometry.dtm_geometry import GeomMaps, illum_geometry, surface_normals
from velarya.synth.geometry.raycast import cast_shadow_mask

__all__ = ["GeomMaps", "illum_geometry", "surface_normals", "cast_shadow_mask"]
