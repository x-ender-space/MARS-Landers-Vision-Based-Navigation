"""Monte-Carlo EDL dispersion campaigns with an evidence-sourced vision error model (plan P4).

v1's 1000-trial campaign (98.8 % success, P99 3.4 m with vision) modelled vision TRN as a Gaussian with
σ≈2 m and called it "validated", while the real-frame validation measured ~168 m. Here the vision model
is pluggable: ``GaussianVision`` reproduces v1; ``EmpiricalVision`` resamples the real-benchmark
per-frame outcomes (fix rate, error, *claimed* σ — so confident-wrong fixes and covariance honesty carry
into the landing statistics) by altitude band. The campaign itself runs through ``TRNNavigator``.
"""

from velarya.montecarlo.campaign import Dispersions, campaign_stats, run_campaign, run_trial
from velarya.montecarlo.vision_models import EmpiricalVision, GaussianVision, VisionErrorModel

__all__ = [
    "Dispersions",
    "EmpiricalVision",
    "GaussianVision",
    "VisionErrorModel",
    "campaign_stats",
    "run_campaign",
    "run_trial",
]
