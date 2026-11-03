"""Additional real-descent sites/cameras for the benchmark (same truth/map machinery as ``m2020.py``).

  * ``m2020_rdcam`` — Perseverance Rover Down-Look Camera (EDL video, 30 fps, 1280×1024) at Jezero, from PDS
    ``mars2020_edlcam_ops_calibrated``; microsecond SCLK in the labels; same SPK/CK/map as LCAM. Covers
    13.4 km → touchdown (LCAM stops at ~100 m). No public camera model → self-calibrated like LCAM.
  * ``msl_mardi``   — Curiosity MARDI descent imager (2012) at Gale, PDS ``MSLMRD_0001`` RDR (DRCX, decoded),
    NAIF ``msl_edl_v01`` SPK/CK, ``MSL_MARDI`` frame + IK (f = 9.7 mm, 7.4 µm px, 1648×1200). Terrain =
    USGS MSL Gale DEM 1 m + 25 cm ortho mosaics (same Equirectangular/sphere convention as Jezero).
    MARDI timestamps are whole seconds: sub-second times are interpolated from frame order (≤0.13 s).
  Second-site data are a different camera, sun, season, terrain and mission — the generalisation test.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from velarya.bench.dataset import BenchFrame, BenchSequence
from velarya.bench.m2020 import KERNELS as M2020_KERNELS
from velarya.bench.m2020 import M2020Paths, _Site, build_terrain
from velarya.bench.pds_io import read_pds_image
from velarya.geometry.camera import PinholeCamera

DATA = "/mnt/mars-trn/v2/data"
GALE_BASE = "https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/Mars/MSL/"


@dataclass
class EdlSite:
    name: str
    kernels: list[str]
    body: str  # SPK body whose position is the camera centre (± lever arm, part of the truth floor)
    att_frame: str  # SPICE frame whose +Z is (nominally) the camera boresight
    utc_end: str  # origin of the local ENU frame (≈ touchdown)
    dtm: str
    ortho: str
    cache: str
    fov_deg: float
    frames: list[tuple[float, str]] = field(default_factory=list)  # (ET, image path)
    min_agl: float = 50.0
    cam_model: dict | None = None  # exact intrinsics + R_cam_in_(att_frame) from the product label (CAHV)
    terrain_levels: tuple = ((600, 0.25), (2500, 0.5), (11000, 2.0), (11000, 8.0))


def _sp():
    import spiceypy as sp

    return sp


def m2020_rdcam_site(stride: int = 1, selection: str = "selected") -> EdlSite:
    sp = _sp()
    p = M2020Paths()
    kern = [os.path.join(p.spice, k) for k in M2020_KERNELS]
    for k in kern:
        sp.furnsh(k)
    path = f"{DATA}/m2020_rdcam/selected.json" if selection == "selected" else f"{DATA}/m2020_rdcam_dense/selected.json"
    sel = json.load(open(path))[::stride]
    frames = []
    for r in sel:
        f = f"{DATA}/m2020_rdcam/" + os.path.basename(r["img"])
        if not os.path.exists(f):
            continue
        sec, frac = f"{r['sclk_name']:.6f}".split(".")
        frames.append((sp.scs2e(-168, f"{sec}.{int(round(int(frac) / 1e6 * 65536))}"), f))
    return EdlSite("m2020_rdcam_jezero", kern, "-168031", "M2020_ROVER", "2021-02-18T20:43:45", p.dtm, p.ortho,
                   p.cache, 60.0, frames)


def msl_mardi_site(stride: int = 1, product: str = "drcl", selection: str = "selected") -> EdlSite:
    sp = _sp()
    d = f"{DATA}/msl_spice"
    kern = ["/mnt/mars-trn/spice/naif0012.tls", "/mnt/mars-trn/spice/pck00010.tpc", "/mnt/mars-trn/spice/de438s.bsp",
            f"{d}/MSL_76_SCLKSCET.00020.tsc", f"{d}/msl_v08.tf", f"{d}/msl_mardi_20120731_c02.ti",
            f"{d}/msl_edl_v01.bsp", f"{d}/msl_edl_v01.bc", f"{d}/msl_struct_v02.bsp"]
    for k in kern:
        sp.furnsh(k)
    allf = json.load(open(f"{DATA}/msl_mardi/all_pre_touchdown.json"))
    # sub-second time from order within each whole-second stamp
    by_sec: dict[str, list[int]] = {}
    for i, m in enumerate(allf):
        by_sec.setdefault(m["image_time_utc"], []).append(i)
    t_of = {}
    for utc, idx in by_sec.items():
        et0 = sp.utc2et(utc)
        for j, i in enumerate(idx):
            t_of[allf[i]["product"]] = et0 + (j + 0.5) / len(idx)  # stamp truncates to the second
    sel = json.load(open(f"{DATA}/msl_mardi/{'selected' if selection == 'selected' else 'selected_all'}.json"))[::stride]
    frames = []
    cam_model = None
    sub = "msl_mardi_drcl" if product == "drcl" else "msl_mardi"
    for m in sel:
        f = f"{DATA}/{sub}/" + os.path.basename(m[f"{product}_img"])
        if os.path.exists(f) and m["product"] in t_of:
            frames.append((t_of[m["product"]], f))
            if cam_model is None and product == "drcl":
                from velarya.bench.pds_io import read_cahv

                cam_model = read_cahv(Path(f).with_suffix(".LBL").read_text(errors="replace"))
    # DRCL = geometrically linearised (distortion removed) to a CAHV pinhole. Its label model is expressed
    # in ROVER_NAV_FRAME with the axis along -Z, i.e. a sign convention that differs from SPICE MSL_ROVER
    # (+Z down, MARDI looks down), so by default attitude comes from SPICE's MSL_MARDI frame and the
    # orientation/FOV go through the normal calibration (the CAHV FOV, ~78° over 2108 px, seeds the grid).
    use_cahv = os.environ.get("VELARYA_MARDI_CAHV") == "1"
    if not use_cahv:
        cam_model = None
    return EdlSite("msl_mardi_gale", kern, "-76", "MSL_ROVER" if cam_model else "MSL_MARDI", "2012-08-06T05:17:57",  # TDB 05:19:04.2 < SPK end 05:19:05.27
                   "/vsicurl/" + GALE_BASE + "MSL_Gale_DEM_Mosaic_1m_v3.tif"
                   if not os.path.exists(f"{DATA}/gale/MSL_Gale_DEM_Mosaic_1m_v3.tif")
                   else f"{DATA}/gale/MSL_Gale_DEM_Mosaic_1m_v3.tif",
                   "/vsicurl/" + GALE_BASE + "MSL_Gale_Orthophoto_Mosaic_25cm_v3.tif",
                   "/mnt/mars-trn/v2/cache_gale", 78.0, frames,
                   # mid level at 1 m: served by the mosaic's internal overview (the 0.5 m level would need the
                   # native 25 cm tiles over HTTP — ~16x the data)
                   terrain_levels=((600, 0.25), (2500, 1.0), (11000, 2.0), (11000, 8.0)), cam_model=cam_model)


SITES = {"m2020_rdcam": m2020_rdcam_site, "msl_mardi": msl_mardi_site}


def load_site_terrain(name: str):
    """Terrain only (for orbital-only fine-tuning at a site)."""
    s = SITES[name if name in SITES else {"gale": "msl_mardi"}[name]]()
    sp = _sp()
    st, _ = sp.spkezr(s.body, sp.utc2et(s.utc_end), "IAU_MARS", "NONE", "MARS")
    site = _Site(np.array(st[:3]) * 1000.0)
    return build_terrain(_paths(s), site, s.terrain_levels)


def _paths(s: EdlSite) -> M2020Paths:
    p = M2020Paths()
    p.dtm, p.ortho, p.cache = s.dtm, s.ortho, s.cache
    Path(s.cache).mkdir(parents=True, exist_ok=True)
    return p


def load_site_sequence(name: str, *, width: int = 512, stride: int = 1, dt_truth: float = 0.1,
                       att_latency_s: float = 0.0, time_offset_s: float = 0.0,
                       selection: str = "selected") -> BenchSequence:
    """``att_latency_s``: camera-clock latency (attitude sampled at et+latency), fitted on a calibration fold."""
    s = SITES[name](stride, selection=selection)
    sp = _sp()
    W1 = sp.utc2et(s.utc_end)
    st, _ = sp.spkezr(s.body, W1, "IAU_MARS", "NONE", "MARS")
    site = _Site(np.array(st[:3]) * 1000.0)
    terrain = build_terrain(_paths(s), site, s.terrain_levels)
    ets_f = [e for e, _ in s.frames]
    W0 = min(ets_f) - 2.0 if ets_f else W1 - 200
    ets = np.arange(W0, W1, dt_truth)
    P, V = [], []
    for et in ets:
        x, _ = sp.spkezr(s.body, et, "IAU_MARS", "NONE", "MARS")
        P.append(site.to_enu(np.array(x[:3]) * 1000.0))
        V.append(site.B @ (np.array(x[3:]) * 1000.0))
    P, V = np.asarray(P), gaussian_filter1d(np.asarray(V), 1, axis=0)
    frames = []
    aspect = None
    for et, f in sorted(s.frames):
        et = et + time_offset_s  # image-time vs SPICE-time offset (fitted on a calibration fold)
        if not (W0 <= et <= W1):
            continue
        img, _ = read_pds_image(f)
        if img.std() < 0.02 or not (0.05 < img.mean() < 0.95):
            continue
        aspect = img.shape[0] / img.shape[1]
        x, _ = sp.spkezr(s.body, et, "IAU_MARS", "NONE", "MARS")
        C = site.to_enu(np.array(x[:3]) * 1000.0)
        R_wc = site.B @ np.asarray(sp.pxform("IAU_MARS", s.att_frame, et + att_latency_s)).T
        if s.cam_model is not None:
            R_wc = R_wc @ s.cam_model["R_cam_in_ref"]
        gz = float(terrain.height(np.array(C[0]), np.array(C[1])))
        if C[2] - gz < s.min_agl:
            continue
        frames.append(BenchFrame(t=float(et - W0), image=img, C_true=C, R_wc_true=R_wc, R_wc_nav=R_wc, ground_z=gz,
                                 meta={"file": os.path.basename(f), "et": float(et)}))
    h = int(round(width * (aspect or 1.0)))
    cam = PinholeCamera.from_fov(s.fov_deg, width, h)
    native = None
    if s.cam_model is not None and frames:
        H0, W0_ = frames[0].image.shape
        cm = s.cam_model
        native = PinholeCamera(cm["fx"], cm["fy"], cm["cx"], cm["cy"], W0_, H0)
        cam = native.scaled(width / W0_)
    return BenchSequence(s.name, frames, terrain, cam, is_real=True,
                         t_truth=ets - W0, P_truth=P, V_truth=V,
                         meta={"site_lon_deg": float(np.degrees(site.lon0) % 360), "site_lat_deg": float(np.degrees(site.lat0)),
                               "n_frames": len(frames), "aspect": aspect, "native_camera": native})
