from __future__ import annotations

import numpy as np

from velarya.geodesy.projection import (
    equirectangular_forward,
    equirectangular_inverse,
    validate_frame_roundtrip,
)
from velarya.ingest.adapters import DownloadItem, plan_download
from velarya.ingest.registry import SOURCES, get_source
from velarya.registration.covariance import sigma_reg_grid
from velarya.registration.isis_wrap import IsisStep, run_isis_step
from velarya.tiling.shardize import ShardSample, read_shard, write_shard
from velarya.tiling.tiler import tile_array

# --- geodesy -----------------------------------------------------------------


def test_projection_roundtrip():
    for lat, lon in [(0, 0), (22.5, 77.4), (-40, 300)]:
        x, y = equirectangular_forward(lat, lon)
        lat2, lon2 = equirectangular_inverse(x, y)
        assert abs(lat2 - lat) < 1e-6
        assert abs(((lon2 - lon + 180) % 360) - 180) < 1e-6


def test_validate_frame_roundtrip_control_points():
    assert validate_frame_roundtrip([(18.4, 77.5), (-4.6, 137.4)])  # Jezero-ish, Gale-ish


# --- registration ------------------------------------------------------------


def test_isis_step_records_provenance_with_fake_runner():
    step = IsisStep(
        program="jigsaw",
        args=["onet=control.net"],
        inputs={"cub": "/x/a.cub"},
        outputs={"net": "/x/control.net"},
        tool_version="8.0",
        timestamp_utc="2026-06-05T00:00:00Z",
    )
    rec = run_isis_step(
        step,
        runner=lambda argv: (0, "ok", ""),
        hasher=lambda p: f"b3:{p}",
    )
    assert rec.step == "jigsaw"
    assert rec.outputs["net"] == "b3:/x/control.net"
    assert rec.tool_versions["isis"] == "8.0"
    assert rec.content_hash()


def test_isis_step_raises_on_failure():
    import pytest

    step = IsisStep("spiceinit", [], {}, {})
    with pytest.raises(RuntimeError, match="failed"):
        run_isis_step(step, runner=lambda argv: (1, "", "boom"), hasher=lambda p: p)


def test_sigma_reg_grid_from_residuals():
    # two cells; one with scatter, one with a single point
    pts = np.array(
        [
            [10.0, 20.0, 1.0, 0.5],
            [10.1, 20.1, -1.0, -0.5],
            [10.2, 20.2, 0.5, 1.0],
            [50.0, 300.0, 2.0, 2.0],
        ]
    )
    grid = sigma_reg_grid(pts, cell_deg=1.0)
    cov = grid.at(10.1, 20.1)
    assert cov.shape == (2, 2)
    assert np.all(np.linalg.eigvalsh(cov) >= 0)  # valid covariance


# --- ingest ------------------------------------------------------------------


def test_registry_has_core_sources_and_lcam_primary():
    assert "ctx_global" in SOURCES
    assert get_source("lcam").role.startswith("PRIMARY")
    assert "ESA" in get_source("hrsc").license


def test_plan_download_flags_esa_for_review():
    items = [
        DownloadItem("ctx_global", "CTX_001", 1 << 30, "public (cite Murray Lab)"),
        DownloadItem("hrsc", "HRSC_001", 1 << 29, "ESA terms - review"),
    ]
    plan = plan_download(items)
    assert plan["n_items"] == 2
    assert plan["total_gib"] > 1.0
    assert plan["needs_license_review"] == ["HRSC_001"]


# --- tiling ------------------------------------------------------------------


def test_tile_array_skips_nodata_and_sets_bounds():
    arr = np.ones((1, 40, 40), dtype=np.float32)
    arr[:, :20, :20] = np.nan  # one quadrant nodata
    transform = (5.0, 0.0, 1000.0, 0.0, -5.0, 2000.0)  # 5 m px
    tiles = tile_array(
        arr, transform=transform, tile=16, overlap=0, nodata_frac_max=0.2, base_id="t"
    )
    # tiles fully inside the nodata quadrant are skipped
    assert all(not np.isnan(t.array).all() for t in tiles)
    assert all(t.maxx > t.minx and t.maxy > t.miny for t in tiles)


def test_shard_roundtrip_matches_loader_layout():
    samples = [
        ShardSample(
            key=f"T{i}",
            array=np.full((2, 8, 8), float(i), np.float32),
            meta={"band_ids": [0, 1], "gsd": 5.0, "thermal_inertia": 200.0 + i},
        )
        for i in range(3)
    ]
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        path = write_shard(samples, f"{d}/000.tar")
        back = read_shard(path)
    assert len(back) == 3
    assert back[0].array.shape == (2, 8, 8)
    assert back[1].meta["gsd"] == 5.0
