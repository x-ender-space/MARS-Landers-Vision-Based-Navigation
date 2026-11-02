"""Self-improvement flywheel (TRN §8) — the strongest, most novel piece.

Every successful landing yields a perfectly-labeled descent sequence for free (orbit-imaged
final position + reconstructed trajectory). The loop:

  new sequence -> auto_label -> few-shot adapt (replay buffer) -> regression gate
              -> renderer calibration -> signed release -> back into the alignment set.

Encoded as a hashed, restartable DAG so each stage is content-addressed and re-running skips
unchanged stages.
"""

from velarya.flywheel.loop import FlywheelContext, FlywheelStep, run_flywheel

__all__ = ["FlywheelContext", "FlywheelStep", "run_flywheel"]
