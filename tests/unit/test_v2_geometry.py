"""v2 geometry: camera, SO(3), terrain ray casting, true-ENU site mapping."""

import numpy as np

from velarya.bench.m2020 import R_MARS, _Site
from velarya.geometry import PinholeCamera, TerrainMap, exp_so3, log_so3, render_view
from velarya.geometry.se3 import nadir_rotation, rot_x
from velarya.geometry.terrain import TerrainPyramid, intersect_terrain


def test_so3_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        w = rng.normal(0, 1, 3)
        w *= min(1.0, 3.0 / np.linalg.norm(w))
        R = exp_so3(w)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-10)
        assert np.allclose(exp_so3(log_so3(R)), R, atol=1e-8)


def test_camera_project_rays_roundtrip_and_jacobian():
    cam = PinholeCamera.from_fov(70, 320, 240)
    rng = np.random.default_rng(1)
    p = np.c_[rng.uniform(-50, 50, (30, 2)), rng.uniform(100, 400, 30)]
    uv, ok = cam.project(p)
    assert ok.all()
    b = cam.rays(uv)
    assert np.allclose(b, p / np.linalg.norm(p, axis=1, keepdims=True), atol=1e-9)
    J = cam.project_jacobian(p)
    eps = 1e-4
    for k in range(3):
        d = np.zeros(3)
        d[k] = eps
        num = (cam.project(p + d)[0] - cam.project(p - d)[0]) / (2 * eps)
        assert np.allclose(J[:, :, k], num, atol=1e-5)


def test_scaled_camera_consistent():
    cam = PinholeCamera.from_fov(60, 256)
    s = cam.scaled(0.5)
    p = np.array([[10.0, -5.0, 100.0]])
    u_full = cam.project(p)[0]
    u_half = s.project(p)[0]
    assert np.allclose((u_full + 0.5) * 0.5 - 0.5, u_half, atol=1e-9)


def _flat_terrain(n=400, gsd=1.0, z=0.0):
    alb = np.add.outer(np.arange(n), np.arange(n)).astype(float)
    return TerrainMap(alb, np.full((n, n), z), -n * gsd / 2, n * gsd / 2, gsd)


def test_nadir_render_on_flat_terrain_hits_plane_at_expected_points():
    T = _flat_terrain(z=5.0)
    cam = PinholeCamera.from_fov(40, 64)
    C = np.array([10.0, -20.0, 205.0])
    v = render_view(T, cam, nadir_rotation(0.0), C)
    assert v.coverage == 1.0
    assert np.allclose(v.points[..., 2], 5.0, atol=1e-6)
    # principal point maps to the nadir point; image x = East, image y = South
    c = v.points[31, 31]
    assert abs(c[0] - C[0]) < 3.5 and abs(c[1] - C[1]) < 3.5
    assert v.points[31, 63, 0] > v.points[31, 0, 0]  # right = east
    assert v.points[63, 31, 1] < v.points[0, 31, 1]  # down = south


def test_intersect_tilted_plane_and_oblique_rays():
    n, gsd = 600, 1.0
    yy, xx = np.mgrid[0:n, 0:n]
    x = -n / 2 + xx * gsd
    dem = 0.1 * x  # 5.7° slope
    T = TerrainMap(np.ones((n, n)), dem, -n / 2, n / 2, gsd)
    C = np.array([0.0, 0.0, 150.0])
    dirs = np.array([[0.3, 0.1, -1.0], [-0.4, 0.2, -1.0], [0.0, 0.0, -1.0]])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    pts, valid = intersect_terrain(T, C, dirs)
    assert valid.all()
    assert np.allclose(pts[:, 2], 0.1 * pts[:, 0], atol=0.05)


def test_downsample_preserves_georeference():
    T = _flat_terrain()
    D = T.downsample(4)
    assert np.allclose(D.albedo(np.array([12.0]), np.array([-30.0])), T.albedo(np.array([12.0]), np.array([-30.0])), rtol=0.02)


def test_pyramid_selects_resolution_by_ground_pixel():
    fine = _flat_terrain(n=200, gsd=0.5)
    coarse = _flat_terrain(n=200, gsd=4.0)
    P = TerrainPyramid([coarse, fine])
    assert P.select(0.3, 0, 0, 20).gsd == 0.5
    assert P.select(5.0, 0, 0, 20).gsd == 4.0
    assert P.select(0.3, 0, 0, 300).gsd == 4.0  # only the coarse level contains a 300 m footprint


def test_site_enu_mapping_uses_true_east_metres():
    lat, lon = np.radians(18.4446), np.radians(77.4508)
    P0 = R_MARS * np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    s = _Site(P0)
    lo, la = s.enu_grid_to_lonlat(np.array([0.0, 1000.0, 0.0]), np.array([0.0, 0.0, 1000.0]))
    assert abs(lo[0] - lon) < 1e-12 and abs(la[0] - lat) < 1e-12
    # 1 km east = 1000/(R cos φ) rad of longitude (equirect map x grows 1/cos φ ≈ 5.4 % faster)
    assert abs((lo[1] - lon) - 1000.0 / (R_MARS * np.cos(lat))) < 1e-9
    assert abs((la[2] - lat) - 1000.0 / R_MARS) < 1e-9
    assert abs(R_MARS * (lo[1] - lon) / 1000.0 - 1.0 / np.cos(lat)) < 1e-6
    assert np.allclose(s.to_enu(P0), 0.0)
    assert abs(s.ground_enu_z(np.array(3000.0), np.array(4000.0), 10.0, 10.0) + 25e6 / (2 * R_MARS)) < 1e-9


def test_oblique_render_valid():
    T = _flat_terrain(n=800)
    cam = PinholeCamera.from_fov(50, 48)
    v = render_view(T, cam, nadir_rotation(0.4) @ rot_x(np.radians(20)), np.array([0.0, 0.0, 200.0]))
    assert v.coverage > 0.95
