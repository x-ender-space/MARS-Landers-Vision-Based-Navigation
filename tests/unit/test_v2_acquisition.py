"""Wide-prior acquisition: rectification + masked NCC + tile-DB retrieval (synthetic plumbing)."""

import numpy as np

from velarya.bench.acquisition import build_tile_db, correlate_window, map_at_gsd, rectify_to_ground
from velarya.bench.synthetic import make_terrain
from velarya.geometry import PinholeCamera, render_view
from velarya.geometry.se3 import nadir_rotation, rot_x


def _setup(seed=0):
    T = make_terrain(n=1200, gsd=4.0, relief_m=40.0, seed=seed)
    cam = PinholeCamera.from_fov(80, 256)
    C = np.array([310.0, -540.0, 1500.0])
    R = nadir_rotation(0.6) @ rot_x(np.radians(12))
    live = np.nan_to_num(render_view(T, cam, R, C).image, nan=0.5) * 0.8 + 0.05
    return T, cam, C, R, live


def test_rectify_then_correlate_finds_camera_nadir():
    T, cam, C, R, live = _setup()
    half = 0.5 * 1500 * np.tan(np.radians(40))
    omap = map_at_gsd(T, 2 * half / 96)
    n = int(round(2 * half / omap.gsd))
    rect, m = rectify_to_ground(live, cam, R, 1500.0 - float(T.height(np.array(C[0]), np.array(C[1]))), half, n)
    assert m.mean() > 0.9
    r = correlate_window(omap, rect, m, (C[0] - 1500, C[0] + 1500, C[1] - 1500, C[1] + 1500))
    assert np.linalg.norm(r.xy - C[:2]) < 3 * omap.gsd
    assert r.ratio > 1.05


def test_tile_db_retrieval_and_compression():
    T, cam, C, R, live = _setup(1)
    half = 300.0
    omap = map_at_gsd(T, 2 * half / 32)
    emb = lambda im: (im - im.mean()).ravel() / (im.std() + 1e-6)  # noqa: E731 - pixel "embedding"
    db = build_tile_db(omap, lambda t: emb(t)[:1024], half, 32, stride_m=half / 2)
    db.compress(64)
    assert db.bytes_q() < db.bytes_fp16() / 10
    i = len(db.centers) // 2
    cx, cy = db.centers[i]
    r, c = omap.world_to_rc(np.array(cx), np.array(cy))
    hp = int(half / omap.gsd)
    tile = omap.ortho[int(r) - hp:int(r) + hp, int(c) - hp:int(c) + hp]
    from scipy.ndimage import zoom
    q = emb(zoom(tile, 32 / tile.shape[0], order=1))[:1024]
    win = (-1e9, 1e9, -1e9, 1e9)
    assert np.allclose(db.query(q, win)[0][0], db.centers[i])
    assert np.linalg.norm(db.query(q, win, compressed=True)[0][0] - db.centers[i]) <= db.stride_m


def test_correlation_template_must_match_map_scale():
    T, cam, C, R, live = _setup(2)
    half = 0.5 * 1500 * np.tan(np.radians(40))
    omap = map_at_gsd(T, 2 * half / 96)
    agl = 1500.0 - float(T.height(np.array(C[0]), np.array(C[1])))
    good = rectify_to_ground(live, cam, R, agl, half, int(round(2 * half / omap.gsd)))
    bad = rectify_to_ground(live, cam, R, agl, half, int(round(2 * half / omap.gsd * 0.8)))  # 25 % scale error
    win = (C[0] - 1500, C[0] + 1500, C[1] - 1500, C[1] + 1500)
    rg, rb = correlate_window(omap, *good, win), correlate_window(omap, *bad, win)
    assert np.linalg.norm(rg.xy - C[:2]) < 3 * omap.gsd
    assert rg.peak > rb.peak
