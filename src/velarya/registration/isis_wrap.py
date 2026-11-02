"""Thin, provenance-capturing wrappers over ISIS / ASP binaries (Spark only).

Each step: records the tool version, hashes inputs, runs in a clean workdir, hashes outputs,
emits a StepRecord. The subprocess runner is injected so the laptop can unit-test the
provenance/orchestration logic with a fake runner (no ISIS needed).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from velarya.provenance.hashing import hash_file
from velarya.provenance.record import StepRecord

# A runner takes argv + returns (returncode, stdout, stderr). Injected for testability.
Runner = Callable[[list[str]], "tuple[int, str, str]"]


@dataclass
class IsisStep:
    program: str  # e.g. "spiceinit", "jigsaw", "pointreg"
    args: list[str]
    inputs: dict[str, str]  # name -> file path
    outputs: dict[str, str]  # name -> file path (expected)
    tool_version: str = "unknown"
    timestamp_utc: str | None = None
    seeds: dict[str, int] = field(default_factory=dict)


def _argv(step: IsisStep) -> list[str]:
    return [step.program, *step.args]


def run_isis_step(
    step: IsisStep,
    *,
    runner: Runner,
    hasher: Callable[[str], str] = hash_file,
) -> StepRecord:
    """Run one ISIS/ASP step and return its provenance record.

    Hashes are computed before/after via ``hasher`` (defaults to content hashing real files;
    tests inject a fake hasher + runner so no binaries or files are required).
    """
    in_hashes = {k: hasher(v) for k, v in step.inputs.items()}
    rc, out, err = runner(_argv(step))
    if rc != 0:
        raise RuntimeError(f"ISIS step '{step.program}' failed (rc={rc}): {err.strip()}")
    out_hashes = {k: hasher(v) for k, v in step.outputs.items()}
    return StepRecord(
        step=step.program,
        inputs=in_hashes,
        outputs=out_hashes,
        tool_versions={"isis": step.tool_version},
        config={"args": step.args},
        timestamp_utc=step.timestamp_utc,
        seeds=step.seeds,
    )
