"""Capabilities + the ``require`` guardrail.

A profile's ``capabilities`` block (see ``conf/profile/*.yaml``) becomes a
:class:`Capabilities` object. Side-effecting verbs call :func:`require` with the
capability they need; on the laptop profile the missing capability raises
:class:`CapabilityError` with a clear message, so downloads/training cannot run there.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any


class Capability(str, Enum):
    ALLOW_DOWNLOAD = "allow_download"
    ALLOW_TRAIN = "allow_train"
    HAS_ISIS = "has_isis"
    HAS_BLENDER = "has_blender"
    FULL_CORPUS = "full_corpus"
    FAISS_GPU = "faiss_gpu"


class CapabilityError(RuntimeError):
    """Raised when a verb requires a capability the active profile does not grant."""


@dataclass(frozen=True)
class Capabilities:
    """The capability flags of the active profile."""

    profile: str
    allow_download: bool = False
    allow_train: bool = False
    has_isis: bool = False
    has_blender: bool = False
    full_corpus: bool = False
    faiss_gpu: bool = False

    @classmethod
    def from_mapping(cls, profile: str, caps: Mapping[str, Any]) -> Capabilities:
        known = {c.value for c in Capability}
        kwargs = {k: bool(v) for k, v in caps.items() if k in known}
        return cls(profile=profile, **kwargs)

    def has(self, cap: Capability) -> bool:
        return bool(getattr(self, cap.value))

    def require(self, cap: Capability, *, action: str | None = None) -> None:
        if not self.has(cap):
            what = action or cap.value
            raise CapabilityError(
                f"'{what}' requires capability '{cap.value}', but the active profile "
                f"'{self.profile}' does not grant it. "
                f"Run this on a profile that does (e.g. profile=spark), or set "
                f"VELARYA_PROFILE. This is a deliberate guardrail, not a bug."
            )


def require(caps: Capabilities, cap: Capability, *, action: str | None = None) -> None:
    """Module-level convenience wrapper around :meth:`Capabilities.require`."""
    caps.require(cap, action=action)
