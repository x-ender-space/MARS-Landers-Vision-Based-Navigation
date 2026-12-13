"""Head B — crater detect + constellation embedding + PnP (TRN §3 step 6).

Detect craters, embed each with a rotation/scale-robust local-constellation descriptor, match
to a spatially-gated catalog, and solve PnP from >=3 correspondences for a metric position
fix with covariance from the reprojection geometry + map registration. Independent of Head A
(fails in different regimes), which is the robustness story.
"""

from velarya.head_b.catalog import Correspondence, CraterCatalog
from velarya.head_b.crater_detect import Crater, detect_craters
from velarya.head_b.crater_embed import constellation_descriptors
from velarya.head_b.head_b import HeadB
from velarya.head_b.pnp import solve_pnp_nadir

__all__ = [
    "Crater",
    "detect_craters",
    "constellation_descriptors",
    "CraterCatalog",
    "Correspondence",
    "solve_pnp_nadir",
    "HeadB",
]
