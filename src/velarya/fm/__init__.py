"""Mars Foundation Encoder (TRN §16).

A shared backbone producing dense per-patch features + pooled embeddings from Martian
orbital imagery + DTM-derived geometry, conditioned on GSD. Trained self-supervised (MAE
baseline; DINOv2 upgrade), then **frozen** — only distilled students fly. The frozen facade
:class:`~velarya.fm.encoder_api.FMEncoder` is the single surface the nav heads import.
"""

from velarya.fm.aggregation import GeM, NetVLAD
from velarya.fm.backbone import FMConfig, FMOutput, MarsViT
from velarya.fm.patch_embed import CrossBandFusion, FlexiblePatchEmbed, meta_token

__all__ = [
    "FMConfig",
    "FMOutput",
    "MarsViT",
    "FlexiblePatchEmbed",
    "CrossBandFusion",
    "meta_token",
    "GeM",
    "NetVLAD",
]
