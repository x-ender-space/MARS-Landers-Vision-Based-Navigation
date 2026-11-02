from __future__ import annotations

from velarya.sim.sweep import sweep_crater_density, sweep_initial_offset


def test_offset_sweep_degrades_gracefully():
    rep = sweep_initial_offset(offsets_m=(10.0, 40.0, 120.0), seed=0)
    pts = rep.by_param("init_offset_m")
    assert len(pts) == 3
    # small offsets stay within budget; the stack must never diverge unboundedly — even the
    # worst case is bounded (the gate coasts on the IMU prior rather than shipping a wrong fix)
    assert pts[0].within_budget
    assert all(p.median_error_m < 1e4 for p in pts)  # no divergence


def test_crater_density_increases_two_head_fusion():
    rep = sweep_crater_density(counts=(20, 200), seed=0)
    pts = rep.by_param("n_craters")
    assert len(pts) == 2
    # denser crater fields -> Head B fires/fuses more often
    assert pts[-1].frac_two_head >= pts[0].frac_two_head
    assert all(p.median_error_m < 30.0 for p in pts)  # Head A carries either way
