"""Head A — dense descent<->orbital render-and-compare (TRN §3 step 5).

Render the expected nadir view from DTM+albedo at the prior pose, align the live frame to it
(photometric/edge), and emit a metric position fix with covariance from the alignment
geometry (never cosine) plus the map registration covariance. Reuses the synth renderer via
the OrbitalRenderer protocol; a FakeRenderer makes it laptop-testable.
"""

from velarya.head_a.head_a import HeadA
from velarya.head_a.pose_cov import REGISTRATION_COV_M2, px_to_metric_cov
from velarya.head_a.render_compare import AlignResult, align_translation

__all__ = ["HeadA", "align_translation", "AlignResult", "px_to_metric_cov", "REGISTRATION_COV_M2"]
