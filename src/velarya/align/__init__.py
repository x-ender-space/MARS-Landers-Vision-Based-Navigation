"""Stage-2 descent alignment — the CLIP step (TRN §16.11 / §4.4).

Freeze the FM; train a descent encoder contrastively into the FM space (InfoNCE + hard
negatives from neighboring terrain), conditioned on altitude/GSD (FiLM) so the appearance
gap (contrastive) and the scale gap (conditioning) are handled separately. Consumes synthetic
descent frames and grows with every mission's real frames (the flywheel).
"""

from velarya.align.contrastive import HardNegativeMiner, info_nce
from velarya.align.descent_encoder import DescentEmbedding, DescentEncoder, FiLM

__all__ = [
    "DescentEncoder",
    "DescentEmbedding",
    "FiLM",
    "info_nce",
    "HardNegativeMiner",
]
