"""EDL phase sequencer — the phase and which sensors are active at each altitude/condition.

A full EDL navigation chain must schedule sensors by phase: through entry *plasma blackout* only the IMU
propagates (no MARCONI radio-nav, no vision); MARCONI comes back after blackout; the RDA turns on ~7 km;
vision TRN runs on parachute + powered descent; terminal hands to crater-PnP / flow. This module is the
single source of truth for that schedule, consumed by the full-EDL sim and the GN&C loop.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class EdlPhase(str, Enum):
    ENTRY = "entry"
    PARACHUTE = "parachute"
    POWERED = "powered"
    TERMINAL = "terminal"


def phase_for(altitude_m: float, chute_deployed: bool, powered_started: bool,
              terminal_alt_m: float = 200.0) -> EdlPhase:
    if not chute_deployed:
        return EdlPhase.ENTRY
    if not powered_started:
        return EdlPhase.PARACHUTE
    return EdlPhase.TERMINAL if altitude_m <= terminal_alt_m else EdlPhase.POWERED


@dataclass
class SensorSchedule:
    blackout_alt_hi_m: float = 90000.0        # plasma blackout entered ~here on the way down
    blackout_alt_lo_m: float = 40000.0        # ...and exited ~here
    marconi_alt_max_m: float = 120000.0       # MARCONI usable below here (when not in blackout)
    rda_alt_max_m: float = 7000.0             # RDA on after front-shield release
    vision_alt_hi_m: float = 4000.0           # TRN vision band (chute + powered)
    vision_alt_lo_m: float = 250.0            # below this, hand to crater-PnP / flow
    altimeter_alt_max_m: float = 7000.0

    def in_blackout(self, altitude_m: float, phase: EdlPhase) -> bool:
        return phase == EdlPhase.ENTRY and self.blackout_alt_lo_m <= altitude_m <= self.blackout_alt_hi_m

    def active(self, altitude_m: float, phase: EdlPhase) -> dict:
        """Which sensors are available right now. IMU is always on; the rest are scheduled."""
        black = self.in_blackout(altitude_m, phase)
        return {
            "imu": True,                                           # always propagating
            "marconi": (not black) and altitude_m <= self.marconi_alt_max_m,
            "rda": altitude_m <= self.rda_alt_max_m,
            "altimeter": altitude_m <= self.altimeter_alt_max_m,
            "vision": phase in (EdlPhase.PARACHUTE, EdlPhase.POWERED)
                      and self.vision_alt_lo_m <= altitude_m <= self.vision_alt_hi_m,
            "sun": phase != EdlPhase.ENTRY,                        # attitude aids once dynamics settle
            "star": phase != EdlPhase.ENTRY,
            "blackout": black,
        }
