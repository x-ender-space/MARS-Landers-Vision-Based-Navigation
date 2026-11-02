"""Map registration — bundle-adjust to the MOLA control net (TRN §5), Spark only.

Idempotent, provenance-capturing subprocess wrappers over ISIS (spiceinit/jigsaw/pointreg)
and Ames Stereo Pipeline, plus extraction of the residual registration covariance Σ_reg that
is carried forward and added to every vision measurement (non-negotiable for honest
uncertainty). The wrappers run on Spark; laptop tests mock the subprocess.
"""

from velarya.registration.covariance import RegistrationCovariance, sigma_reg_grid
from velarya.registration.isis_wrap import IsisStep, run_isis_step

__all__ = [
    "RegistrationCovariance",
    "sigma_reg_grid",
    "IsisStep",
    "run_isis_step",
]
