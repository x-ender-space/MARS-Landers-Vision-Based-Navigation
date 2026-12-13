"""Atmosphere model sanity + entry/parachute trajectory generator produces a credible EDL profile."""
from __future__ import annotations

import numpy as np

from velarya.landing.atmosphere import atmosphere, mach
from velarya.landing.entry import EntryConfig, generate_edl_trajectory


def test_atmosphere_decreases_with_altitude():
    surf = atmosphere(0.0)
    hi = atmosphere(30000.0)
    assert 0.010 < surf["density"] < 0.030        # Mars surface ~0.015-0.020 kg/m^3
    assert hi["density"] < surf["density"]          # thins with altitude
    assert hi["pressure_kpa"] < surf["pressure_kpa"]
    assert 200.0 < surf["speed_of_sound"] < 260.0   # ~240 m/s on Mars
    assert mach(470.0, 0.0) > 1.5                    # ~470 m/s is supersonic


def test_edl_trajectory_profile_is_credible():
    tr = generate_edl_trajectory(EntryConfig())
    # reaches powered-descent start
    assert tr.h[-1] <= 2000.0 + 50.0
    assert "parachute" in tr.events                  # chute deployed
    _, h_dep, v_dep = tr.events["parachute"]
    assert 2000.0 < h_dep < 12000.0                  # deploy in a sensible band
    # monotone descent after entry, decelerates a lot
    assert tr.v[-1] < 300.0                           # subsonic-ish at powered start
    assert tr.v[0] > tr.v[-1]                          # decelerated from entry speed
    assert np.all(np.diff(tr.h) <= 1.0)               # altitude never increases
    assert tr.t[-1] > 60.0                             # EDL takes minutes


def test_phase_labels_sequence():
    tr = generate_edl_trajectory()
    assert tr.phase[0] == "entry"
    assert tr.phase[-1] == "parachute"                 # ends under chute at powered handover
    # entry precedes parachute in the label stream
    first_chute = tr.phase.index("parachute")
    assert all(p == "entry" for p in tr.phase[:first_chute])
