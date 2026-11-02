"""Tiling: raster -> tiles -> WebDataset tar shards on NVMe (TRN §16.6 / §16.13).

I/O, not FLOPs, is the SSL bottleneck, so the ``.npy`` prototype is converted to tar shards.
The windowing logic + shard writer/reader are pure-stdlib/numpy and laptop-testable; the
rasterio read is the (Spark-only) GDAL boundary in velarya.synth.geometry.raster_io.
"""

from velarya.tiling.shardize import read_shard, write_shard
from velarya.tiling.tiler import TileSpec, tile_array

__all__ = ["tile_array", "TileSpec", "write_shard", "read_shard"]
