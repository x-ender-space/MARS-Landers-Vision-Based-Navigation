"""MARCONI radio-nav, RDA, phase scheduling, and FDIR — the full-EDL sensor-suite modules."""
from __future__ import annotations

import numpy as np

from velarya.estimator.ins import ErrorStateINS, IMUNoise
from velarya.landing.fdir import SensorHealth, imu_saturated, nis_gate
from velarya.landing.phases import EdlPhase, SensorSchedule, phase_for
from velarya.landing.radio_nav import MarconiConstellation, default_constellation
from velarya.landing.rda import RadarDopplerAltimeter


# ---- MARCONI ----
def test_marconi_horizontal_fix_is_100m_class():
    rng = np.random.default_rng(0)
    con = default_constellation()
    true = np.array([120.0, -75.0, 1500.0])
    idx, pr = con.measure(true, rng)
    assert len(idx) >= 4                                   # enough beacons visible from above
    fix, cov = con.position_fix(idx, pr, guess=np.zeros(3))
    assert np.linalg.norm((fix - true)[:2]) < 150.0        # HORIZONTAL ~100 m class (per the literature)
    # NB: vertical is weakly observable from a near-overhead constellation (VDOP + clock-bias
    # correlation) -> altitude must come from the RDA/laser altimeter, which is the real architecture.


def test_ins_range_update_reduces_horizontal_error():
    rng = np.random.default_rng(1)
    con = MarconiConstellation(beacon_pos=default_constellation().beacon_pos, clock_bias_sigma_m=0.0)
    true = np.array([120.0, -75.0, 1500.0])
    ins = ErrorStateINS(p=true + np.array([150.0, -120.0, 0.0]), v=np.zeros(3), q=np.array([1.0, 0, 0, 0]),
                        P=np.diag([200.0**2]*3 + [1]*3 + [1e-2]*3 + [1e-2]*3 + [1e-4]*3), noise=IMUNoise())
    before = np.linalg.norm((ins.position - true)[:2])
    for _ in range(4):
        idx, pr = con.measure(true, rng)
        for j, r in zip(idx, pr, strict=False):
            ins.update_range(con.beacon_pos[j], r, con.range_sigma_m)
    assert np.linalg.norm((ins.position - true)[:2]) < before * 0.5


def test_marconi_silent_in_blackout():
    con = default_constellation()
    idx, pr = con.measure(np.array([0.0, 0, 50000.0]), np.random.default_rng(1), in_blackout=True)
    assert len(idx) == 0


# ---- RDA ----
def test_rda_activation_and_measurements():
    rda = RadarDopplerAltimeter(activation_alt_m=7000.0)
    assert rda.measure(10000.0, np.array([5.0, 0, -40.0]), np.random.default_rng(0)) is None  # off above 7 km
    out = rda.measure(3000.0, np.array([5.0, -3.0, -42.0]), np.random.default_rng(0))
    assert out is not None
    alt, cov_alt, vel, cov_v = out
    assert abs(alt - 3000.0) < 20.0
    assert np.allclose(vel, [5.0, -3.0, -42.0], atol=1.0)


# ---- phase scheduling ----
def test_phase_sequence_and_sensor_schedule():
    assert phase_for(60000, chute_deployed=False, powered_started=False) == EdlPhase.ENTRY
    assert phase_for(5000, chute_deployed=True, powered_started=False) == EdlPhase.PARACHUTE
    assert phase_for(1000, chute_deployed=True, powered_started=True) == EdlPhase.POWERED
    assert phase_for(100, chute_deployed=True, powered_started=True) == EdlPhase.TERMINAL
    sch = SensorSchedule()
    # in blackout: IMU only, no MARCONI/vision
    a = sch.active(60000, EdlPhase.ENTRY)
    assert a["imu"] and a["blackout"] and not a["marconi"] and not a["vision"]
    # parachute at 3 km: MARCONI, RDA, vision all on
    b = sch.active(3000, EdlPhase.PARACHUTE)
    assert b["imu"] and b["marconi"] and b["rda"] and b["vision"] and not b["blackout"]
    # terminal at 150 m: vision handed off (below the band), RDA still on
    c = sch.active(150, EdlPhase.TERMINAL)
    assert c["rda"] and not c["vision"]


# ---- FDIR ----
def test_imu_saturation_detected():
    assert imu_saturated(np.array([0.0, 0, 200.0]), np.zeros(3))      # 200 m/s^2 over the 160 limit
    assert not imu_saturated(np.array([0.0, 0, 30.0]), np.array([0.1, 0, 0]))


def test_nis_gate_rejects_outliers():
    S = np.eye(3) * 4.0
    ok, nis = nis_gate(np.array([1.0, -1.0, 0.5]), S)            # small innovation -> accept
    assert ok
    bad, _ = nis_gate(np.array([30.0, 0.0, 0.0]), S)             # huge innovation -> reject
    assert not bad


def test_sensor_health_isolates_persistent_faults():
    h = SensorHealth(max_consecutive=3)
    for _ in range(3):
        h.report("rda", accepted=False)
    assert not h.healthy("rda") and "rda" in h.faulted
    h.report("marconi", accepted=True)
    assert h.healthy("marconi")
