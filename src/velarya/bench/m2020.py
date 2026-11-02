"""Real Mars 2020 descent benchmark loader (DGX; needs spiceypy + rasterio + the OWC data).

Fixes three v1 geometry errors found while building v2:
  1. **Map scale.** The Jezero DTM/ortho are Equirectangular with standard parallel 0 (x = R·λ), so map
     x is stretched by 1/cos(18.4°) ≈ +5.4 % vs true east metres. v1 added SPICE ENU metres straight onto
     map x. Here the map is resampled onto a true local-ENU grid at the landing site (exact sphere
     geometry, curvature sag included).
  2. **Frame time.** The LVS filename fraction (``…_0666952774_666…``) is milliseconds, but SPICE SCLK's
     fine field counts 1/65536 s; v1 passed ``"666952774.666"`` → 0.010 s instead of 0.666 s (≤1 s error ≈
     tens of metres at descent speed). ``sclk_fraction="decimal"`` converts properly; ``"ticks"``
     reproduces v1 for A/B.
  3. **Camera frame.** v1 compared against a north-up nadir crop; here each frame carries its full
     camera attitude from the descent CK (rover frame), refined by the calibration split.

Heavy rasters are read once (decimated, area-averaged) and cached as .npz on the OWC.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

from velarya.bench.dataset import BenchFrame, BenchSequence
from velarya.geometry.camera import PinholeCamera
from velarya.geometry.terrain import TerrainMap, TerrainPyramid

R_MARS = 3396190.0
KERNELS = [
    "naif0012.tls", "pck00010.tpc", "m2020_168_sclkscet_refit_v16.tsc", "de438s.bsp", "m2020_edl_v01.bsp",
    "m2020_v04.tf", "m2020_struct_v00.ti", "m2020_struct_v01.bsp", "m2020_edl_v01.bc",
]


@dataclass
class M2020Paths:
    spice: str = "/mnt/mars-trn/spice"
    lcam: str = "/mnt/mars-trn/corpus/raw/m2020_lcam"
    dtm: str = "/mnt/mars-trn/corpus/raw/trn_dtm/JEZ_hirise_soc_006_DTM_MOLAtopography_DeltaGeoid_1m_Eqc_latTs0_lon0_blend40.tif"
    ortho: str = "/mnt/mars-trn/corpus/raw/trn_dtm/JEZ_hirise_soc_006_orthoMosaic_25cm.tif"
    cache: str = "/mnt/mars-trn/v2/cache"
    utc_start: str = "2021-02-18T20:40:30"
    utc_end: str = "2021-02-18T20:43:45"


class _Site:
    """Local ENU tangent frame at the landing site (origin = descent-stage position at ``utc_end``)."""

    def __init__(self, P0: np.ndarray):
        self.P0 = P0
        _, self.lon0, self.lat0 = _reclat(P0)
        lo, la = self.lon0, self.lat0
        self.E = np.array([-np.sin(lo), np.cos(lo), 0.0])
        self.N = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
        self.U = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
        self.B = np.stack([self.E, self.N, self.U])  # IAU -> ENU rows

    def to_enu(self, X_iau: np.ndarray) -> np.ndarray:
        return (np.asarray(X_iau) - self.P0) @ self.B.T

    def enu_grid_to_lonlat(self, E: np.ndarray, N: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Tangent-plane (E,N) -> radially projected sphere lon/lat (radians)."""
        S = self.U * R_MARS
        Q = S[None] + E.reshape(-1, 1) * self.E[None] + N.reshape(-1, 1) * self.N[None]
        q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
        lon = np.arctan2(q[:, 1], q[:, 0])
        lat = np.arcsin(np.clip(q[:, 2], -1, 1))
        return lon.reshape(E.shape), lat.reshape(E.shape)

    def ground_enu_z(self, E, N, h, h_site) -> np.ndarray:
        """ENU up-coordinate of terrain at (E,N) with height h (curvature sag d²/2R included)."""
        d2 = E**2 + N**2
        return (h - h_site) - d2 / (2.0 * R_MARS)


def _reclat(P):
    r = np.linalg.norm(P)
    return r, float(np.arctan2(P[1], P[0])), float(np.arcsin(P[2] / r))


def _sp():
    import spiceypy as sp

    return sp


def load_spice(paths: M2020Paths) -> None:
    sp = _sp()
    for k in KERNELS:
        sp.furnsh(os.path.join(paths.spice, k))


def frame_et(fname: str, sclk_fraction: str = "decimal") -> float:
    """ET of an LVS PNG from its SCLK-bearing filename."""
    sp = _sp()
    b = os.path.basename(fname).split("_")
    sec = int(b[2])
    frac = b[3][:3]
    if sclk_fraction == "ticks":  # v1 behaviour (wrong): fraction digits read as 1/65536 ticks
        return sp.scs2e(-168, f"{sec}.{frac}")
    ticks = int(round(int(frac) / 1000.0 * 65536))
    return sp.scs2e(-168, f"{sec}.{ticks}")


def _read_raster_enu(path: str, site: _Site, half_m: float, gsd: float, h_site: float | None,
                     kind: str, cache: Path) -> np.ndarray:
    """Resample a raster onto a true-ENU grid centred on the site (cached)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds

    key = cache / f"{kind}_{int(half_m)}m_{gsd:g}.npy"  # cache is per site directory
    if key.exists():
        return np.load(key)
    n = int(round(2 * half_m / gsd)) + 1
    coords = (np.arange(n) - (n - 1) / 2) * gsd
    E, N = np.meshgrid(coords, -coords)  # row 0 = north
    lon, lat = site.enu_grid_to_lonlat(E, N)
    lon = np.mod(lon, 2 * np.pi)
    mx, my = R_MARS * lon, R_MARS * lat
    with rasterio.open(path) as ds:
        pad = 4 * gsd
        x0, x1 = mx.min() - pad, mx.max() + pad
        y0, y1 = my.min() - pad, my.max() + pad
        b = ds.bounds
        x0, x1 = max(x0, b.left), min(x1, b.right)
        y0, y1 = max(y0, b.bottom), min(y1, b.top)
        win = from_bounds(x0, y0, x1, y1, ds.transform)
        src_res = abs(ds.transform.a)
        # remote (/vsicurl) mosaics: decimate by the full factor so GDAL serves the read from the matching
        # internal overview instead of fetching native tiles; local files keep ~1.5 samples per output pixel
        dec = max(1, int(gsd / src_res / (1.0 if str(path).startswith("/vsicurl/") else 1.5)))
        h = max(1, int(round(win.height / dec)))
        w = max(1, int(round(win.width / dec)))
        if str(path).startswith("/vsicurl/"):
            arr = _read_blocks(ds, win, h, w)
        else:
            arr = ds.read(1, window=win, out_shape=(h, w), resampling=Resampling.average, masked=True)
            arr = np.ma.filled(arr.astype(np.float32), np.nan)
        if ds.nodata is not None:
            arr[arr == np.float32(ds.nodata)] = np.nan
        if kind == "dtm":
            arr[(arr < -1e30) | (arr <= -32000)] = np.nan
        elif kind == "ortho":
            arr[arr <= 0] = np.nan
        wt = ds.window_transform(win)
        sx = wt.a * (win.width / w)
        sy = wt.e * (win.height / h)
        col = (mx - wt.c) / sx - 0.5
        row = (my - wt.f) / sy - 0.5
    valid = np.isfinite(arr)
    fill = np.where(valid, arr, np.nanmedian(arr) if valid.any() else 0.0)
    out = map_coordinates(fill, [row.ravel(), col.ravel()], order=1, mode="constant", cval=np.nan).reshape(E.shape)
    vm = map_coordinates(valid.astype(np.float32), [row.ravel(), col.ravel()], order=1, mode="constant", cval=0).reshape(E.shape)
    out[vm < 0.99] = np.nan
    if kind == "dtm" and h_site is not None:
        out = site.ground_enu_z(E, N, out, h_site).astype(np.float32)
    cache.mkdir(parents=True, exist_ok=True)
    np.save(key, out.astype(np.float32))
    return out.astype(np.float32)


def _read_blocks(ds, win, h: int, w: int, block: int = 1024, retries: int = 6) -> np.ndarray:
    """Remote raster read in output blocks with per-block retries (S3 range requests fail transiently)."""
    import time as _t

    from rasterio.enums import Resampling
    from rasterio.windows import Window

    out = np.full((h, w), np.nan, np.float32)
    sx, sy = win.width / w, win.height / h
    for r0 in range(0, h, block):
        for c0 in range(0, w, block):
            bh, bw = min(block, h - r0), min(block, w - c0)
            sub = Window(win.col_off + c0 * sx, win.row_off + r0 * sy, bw * sx, bh * sy)
            for k in range(retries):
                try:
                    a = ds.read(1, window=sub, out_shape=(bh, bw), resampling=Resampling.average, masked=True)
                    out[r0:r0 + bh, c0:c0 + bw] = np.ma.filled(a.astype(np.float32), np.nan)
                    break
                except Exception:  # noqa: BLE001 - transient HTTP failure: back off and retry
                    if k == retries - 1:
                        raise
                    _t.sleep(2.0 * (k + 1))
    return out


def build_terrain(paths: M2020Paths, site: _Site,
                  levels: tuple[tuple[float, float], ...] = ((600, 0.25), (2500, 0.5), (11000, 2.0), (11000, 8.0))
                  ) -> TerrainPyramid:
    """Terrain pyramid in true ENU. ``levels`` = (half-extent m, gsd m)."""
    cache = Path(paths.cache)
    # site height from the DTM at the site's own lon/lat
    hs = _read_raster_enu(paths.dtm, site, 20.0, 1.0, None, "dtm_raw_site", cache)
    h_site = float(np.nanmedian(hs))
    maps = []
    for half, gsd in levels:
        dem = _read_raster_enu(paths.dtm, site, half, gsd, h_site, "dtm", cache)
        ort = _read_raster_enu(paths.ortho, site, half, gsd, None, "ortho", cache)
        # no-data: keep the map rectangular; heights get the median, ortho NaN stays NaN (=invalid render)
        dem = np.where(np.isfinite(dem), dem, np.nanmedian(dem)).astype(np.float32)
        n = dem.shape[0]
        x0 = -(n - 1) / 2 * gsd
        maps.append(TerrainMap(ort, dem, x0, -x0, gsd))
    return TerrainPyramid(maps)


def load_m2020_sequence(
    paths: M2020Paths | None = None,
    *,
    width: int = 512,
    fov_deg: float = 90.0,
    sclk_fraction: str = "decimal",
    min_agl: float = 60.0,
    dt_truth: float = 0.1,
    terrain_levels=None,
) -> BenchSequence:
    from PIL import Image

    paths = paths or M2020Paths()
    sp = _sp()
    load_spice(paths)
    W0, W1 = sp.utc2et(paths.utc_start), sp.utc2et(paths.utc_end)
    st, _ = sp.spkezr("-168031", W1, "IAU_MARS", "NONE", "MARS")
    site = _Site(np.array(st[:3]) * 1000.0)
    ets = np.arange(W0, W1, dt_truth)
    P, V = [], []
    for et in ets:
        s, _ = sp.spkezr("-168031", et, "IAU_MARS", "NONE", "MARS")
        P.append(site.to_enu(np.array(s[:3]) * 1000.0))
        V.append(site.B @ (np.array(s[3:]) * 1000.0))
    P, V = np.asarray(P), gaussian_filter1d(np.asarray(V), 1, axis=0)
    terrain = build_terrain(paths, site, terrain_levels) if terrain_levels else build_terrain(paths, site)
    frames = []
    for fn in sorted(glob.glob(os.path.join(paths.lcam, "*.png"))):
        et = frame_et(fn, sclk_fraction)
        if not (W0 <= et <= W1):
            continue
        a = np.asarray(Image.open(fn).convert("L"), np.float32) / 255.0
        if a.std() < 18 / 255 or not (15 / 255 < a.mean() < 240 / 255):
            continue  # heatshield-in-view / saturated frames, as v1
        s, _ = sp.spkezr("-168031", et, "IAU_MARS", "NONE", "MARS")
        C = site.to_enu(np.array(s[:3]) * 1000.0)
        Rck = np.asarray(sp.pxform("IAU_MARS", "M2020_ROVER", et))  # IAU -> rover
        R_wc = site.B @ Rck.T  # rover(=nominal camera) -> ENU; camera z = rover +Z (down-looking)
        try:
            gz = float(terrain.height(np.array(C[0]), np.array(C[1])))
        except Exception:  # noqa: BLE001
            gz = 0.0
        if C[2] - gz < min_agl:
            continue
        frames.append(BenchFrame(t=float(et - W0), image=a, C_true=C, R_wc_true=R_wc, R_wc_nav=R_wc, ground_z=gz,
                                 meta={"file": os.path.basename(fn), "et": float(et)}))
    lon, lat = np.degrees(site.lon0) % 360, np.degrees(site.lat0)
    return BenchSequence(
        "m2020_lvs_jezero", frames, terrain, PinholeCamera.from_fov(fov_deg, width), is_real=True,
        t_truth=ets - W0, P_truth=P, V_truth=V,
        meta={"site_lon_deg": lon, "site_lat_deg": lat, "sclk_fraction": sclk_fraction,
              "n_frames": len(frames), "truth": "SPICE -168031 (m2020_edl_v01.bsp) + CK m2020_edl_v01.bc"},
    )
