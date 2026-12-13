"""HDA: slope/roughness detect real hazards, safe-site selection avoids them, retarget diverts."""
from __future__ import annotations

import numpy as np

from velarya.landing.hazard import (
    hazard_map,
    image_hazard,
    roughness_map,
    safe_sites,
    select_landing_site,
    slope_map,
)


def _synthetic_dtm(n=120, gsd=1.0):
    """Flat plain with a tilted ramp (slope hazard) and a boulder field (roughness hazard)."""
    rng = np.random.default_rng(0)
    dtm = np.zeros((n, n), float)
    yy, xx = np.mgrid[0:n, 0:n]
    ramp = np.clip(xx - 0.7 * n, 0, None)                                    # cells past 0.7n
    dtm += gsd * np.tan(np.radians(25.0)) * ramp                            # 25deg ramp on the right
    # boulder field: sharp bumps in a patch (top-left)
    for _ in range(60):
        r, c = rng.integers(5, n // 3, 2)
        dtm[r - 1:r + 2, c - 1:c + 2] += rng.uniform(0.4, 1.0)
    return dtm, gsd


def test_slope_and_roughness_flag_the_right_regions():
    dtm, gsd = _synthetic_dtm()
    s = slope_map(dtm, gsd)
    r = roughness_map(dtm, gsd)
    n = dtm.shape[0]
    assert s[n // 2, int(0.85 * n)] > 15.0          # the ramp is steep
    assert s[n // 2, n // 2] < 5.0                   # the plain is flat
    assert r[n // 6, n // 6] > r[n // 2, n // 2]     # boulder field rougher than the plain


def test_hazard_map_and_safe_sites_avoid_hazards():
    dtm, gsd = _synthetic_dtm()
    score, unsafe = hazard_map(dtm, gsd, max_slope_deg=15.0, max_roughness_m=0.3)
    assert unsafe.mean() > 0.02 and unsafe.mean() < 0.8       # some but not all is unsafe
    sites = safe_sites(unsafe, gsd, lander_radius_m=3.0, max_sites=10)
    assert len(sites) >= 1
    for s in sites:
        assert not unsafe[s.row, s.col]                      # every chosen site is on safe ground
        assert s.clearance_m >= 3.0                          # footprint fits


def test_select_landing_site_retargets_off_a_hazard():
    dtm, gsd = _synthetic_dtm()
    _, unsafe = hazard_map(dtm, gsd)
    # target placed in the boulder field (unsafe) -> must divert to a safe cell
    target = (dtm.shape[0] // 6, dtm.shape[1] // 6)
    site = select_landing_site(target, unsafe, gsd, lander_radius_m=3.0)
    assert site is not None
    assert not unsafe[site.row, site.col]
    assert site.dist_to_target_m > 0                          # it actually moved off the hazard


def test_image_hazard_responds_to_rocks_and_shadows():
    img = np.full((80, 80), 0.5, float)
    img[40, 40] = 1.0            # bright rock edge
    img[10:14, 10:14] = 0.05     # dark shadow/pit
    h = image_hazard(img)
    assert h[40, 40] > 0.3 or h[39, 40] > 0.3
    assert h[11, 11] > 0.3
    assert h[60, 60] < 0.2       # flat mid-grey is safe
