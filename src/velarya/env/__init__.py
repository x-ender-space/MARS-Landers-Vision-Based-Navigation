"""Environment detection + capability gating.

The three-way laptop/Spark/cloud split is encoded as Hydra *profiles*. This package
turns a resolved profile into a :class:`~velarya.env.profiles.Capabilities` object and
provides the guardrails (:func:`require`) that make "no downloads / no training on the
laptop" impossible to violate by accident.
"""

from velarya.env.detect import detect_profile
from velarya.env.profiles import Capabilities, Capability, CapabilityError, require

__all__ = [
    "Capabilities",
    "Capability",
    "CapabilityError",
    "require",
    "detect_profile",
]
