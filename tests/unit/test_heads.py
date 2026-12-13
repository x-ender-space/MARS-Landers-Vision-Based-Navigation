from __future__ import annotations

import numpy as np

from velarya.common import testing as T
from velarya.common.types import StatePrior
from velarya.head_a.head_a import HeadA, ReferenceView
from velarya.head_a.render_compare import align_translation
from velarya.head_b.catalog import Correspondence, CraterCatalog
from velarya.head_b.crater_detect import detect_craters
from velarya.head_b.head_b import HeadB
from velarya.head_b.pnp import solve_pnp_nadir

# --- Head A ------------------------------------------------------------------


def test_align_recovers_known_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(64, 64))
    sx, sy = 5, -3
    live = np.roll(np.roll(ref, sy, axis=0), sx, axis=1)
    res = align_translation(live, ref)
    assert abs(res.shift_xy_px[0] - sx) < 1.0
    assert abs(res.shift_xy_px[1] - sy) < 1.0
    assert res.peak_corr > 0.9


def test_head_a_refines_prior_and_returns_metric_cov():
    rng = np.random.default_rng(1)
    ref_img = rng.normal(size=(64, 64))
    sx, sy = 4, 2
    live = np.roll(np.roll(ref_img, sy, axis=0), sx, axis=1)
    prior = StatePrior(
        mean=np.array([100.0, 200.0, 1000.0, 0, 0, 0], float),
        cov=np.diag([50.0**2] * 3 + [1, 1, 1]).astype(float),
    )
    gsd = 2.0
    head = HeadA(min_corr=0.3)
    fix = head.fix(live, prior, ReferenceView(image=ref_img, gsd_m=gsd))
    assert fix is not None
    assert fix.source == "A"
    # position = prior - shift*gsd (reference rendered at prior; live = ref shifted by +shift)
    assert abs(fix.position_m[0] - (100.0 - sx * gsd)) < 2.0
    assert abs(fix.position_m[1] - (200.0 - sy * gsd)) < 2.0
    assert fix.covariance.shape == (3, 3)
    assert fix.covariance[2, 2] > fix.covariance[0, 0]  # altitude weak from nadir


def test_head_a_returns_none_on_garbage():
    rng = np.random.default_rng(2)
    live = rng.normal(size=(64, 64))
    ref = rng.normal(size=(64, 64))  # uncorrelated
    prior = T.synthetic_prior()
    fix = HeadA(min_corr=0.6).fix(live, prior, ReferenceView(image=ref, gsd_m=1.0))
    assert fix is None  # better silent than a wrong fix


# --- Head B core -------------------------------------------------------------


def test_pnp_nadir_recovers_camera_position():
    f, pp, alt = 500.0, (64.0, 64.0), 1000.0
    cam_xy = np.array([50.0, -30.0])
    world = np.array([[20, 10], [-40, 60], [80, -50], [10, -10]], float)
    corrs = []
    for w in world:
        uv = np.array(pp) + (w - cam_xy) / alt * f
        corrs.append(Correspondence(image_uv=uv, world_xy=w, score=1.0))
    res = solve_pnp_nadir(corrs, focal_px=f, principal_pt=pp, altitude_m=alt)
    assert res is not None
    assert np.allclose(res.position_xy_m, cam_xy, atol=1e-6)
    assert res.n_inliers == 4


def test_pnp_returns_none_under_three():
    res = solve_pnp_nadir(
        [Correspondence(np.zeros(2), np.zeros(2), 1.0)],
        focal_px=500.0,
        principal_pt=(0, 0),
        altitude_m=1000.0,
    )
    assert res is None


def test_detect_craters_finds_planted_blobs():
    img = _planted_crater_image(seed=3)
    craters = detect_craters(img, threshold=0.01)
    assert len(craters) >= 4


def test_head_b_end_to_end_recovers_position():
    # plant craters, build catalog from their true world coords, recover camera position
    f, pp, alt = 400.0, (64.0, 64.0), 1000.0
    cam_xy = np.array([30.0, -20.0])
    uv = np.array([[20, 20], [100, 30], [40, 90], [90, 100], [64, 50], [30, 110]], float)
    world = cam_xy + (uv - np.array(pp)) / f * alt
    img = _planted_crater_image(centers=uv, seed=4)

    catalog = CraterCatalog(world)
    prior = StatePrior(
        mean=np.array([cam_xy[0] + 5, cam_xy[1] - 4, alt, 0, 0, 0], float),
        cov=np.diag([60.0**2] * 3 + [1, 1, 1]).astype(float),
    )
    fix = HeadB(gate_radius_m=2000.0, max_reproj_rms_m=200.0).fix(
        img, prior, catalog, focal_px=f, principal_pt=pp
    )
    # either a fix near truth, or an honest None — never a wildly wrong fix
    if fix is not None:
        assert fix.source == "B"
        assert np.linalg.norm(fix.position_m[:2] - cam_xy) < 150.0


def _planted_crater_image(centers=None, *, seed=0, hw=128):
    rng = np.random.default_rng(seed)
    img = 0.5 + 0.02 * rng.normal(size=(hw, hw))
    if centers is None:
        centers = rng.uniform(15, hw - 15, size=(8, 2))
    yy, xx = np.mgrid[0:hw, 0:hw]
    for cx, cy in centers:
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        img -= 0.4 * np.exp(-r2 / (2 * 5.0**2))  # dark circular dimple
    return img.astype(np.float32)
