"""Real-image metric benchmark — the single adoption gate (plan P1).

Every v1 headline accuracy (0.16 m full descent, 0.99 m "real render vision") rendered the live frame
and the reference from the same source. The only real-descent metric numbers were 168–2350 m. This
package scores navigation **in metres against SPICE ground truth on real Perseverance LVS frames**, with
the camera self-calibrated on a disjoint split, and logs every run to the results registry.

  dataset.py   — BenchFrame / BenchSequence (frames + truth + terrain + camera)
  synthetic.py — laptop-runnable synthetic sequences (plumbing tests only; flagged ``is_real=False``)
  m2020.py     — real loader (SPICE truth, descent CK attitude, LVS PNGs, Jezero DTM+ortho in true ENU)
  calibrate.py — camera FOV / image orientation / mounting self-calibration on a calibration split
  runner.py    — single-frame protocol (dispersed priors) and INS sequence replay; metrics; registry
"""

from velarya.bench.dataset import BenchFrame, BenchSequence
from velarya.bench.runner import FrameResult, run_sequence, run_single_frame, summarize

__all__ = ["BenchFrame", "BenchSequence", "FrameResult", "run_sequence", "run_single_frame", "summarize"]
