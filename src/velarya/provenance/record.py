"""Provenance records: who made what, from what, with which tools.

A :class:`StepRecord` is written next to every processing step's outputs; a
:class:`ProvenanceRecord` aggregates the DAG of steps into the release manifest. Timestamps
are injected by the caller (never read from the clock here) so records are reproducible and
this module stays pure/testable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from velarya.common.frames import FRAME_HASH
from velarya.provenance.hashing import algo, hash_json_obj


@dataclass
class StepRecord:
    """One content-addressed processing step."""

    step: str
    inputs: dict[str, str]  # name -> content hash
    outputs: dict[str, str]  # name -> content hash
    tool_versions: dict[str, str] = field(default_factory=dict)
    config: dict = field(default_factory=dict)
    git_commit: str | None = None
    host_profile: str | None = None
    timestamp_utc: str | None = None  # injected by caller; not read from the clock
    seeds: dict[str, int] = field(default_factory=dict)
    frame_hash: str = FRAME_HASH
    hash_algo: str = field(default_factory=algo)

    def content_hash(self) -> str:
        """Stable hash over the step definition (excluding its own hash field)."""
        d = asdict(self)
        return hash_json_obj(d)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["record_hash"] = self.content_hash()
        return d


@dataclass
class ProvenanceRecord:
    """Aggregate of all steps that produced a release bundle."""

    steps: list[StepRecord] = field(default_factory=list)

    def add(self, step: StepRecord) -> None:
        self.steps.append(step)

    def root_hash(self) -> str:
        return hash_json_obj([s.content_hash() for s in self.steps])

    def to_dict(self) -> dict:
        return {"steps": [s.to_dict() for s in self.steps], "root_hash": self.root_hash()}
