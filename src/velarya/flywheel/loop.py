"""The flywheel as a hashed, restartable DAG (TRN §8.1).

Each step is content-addressed by (name, input hash); a cache lets a re-run skip stages whose
inputs are unchanged. Steps are injected (the real auto-label/adapt/calibrate/release logic
lives in their own modules) so the orchestration is testable without GPUs or data.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from velarya.provenance.hashing import hash_json_obj
from velarya.provenance.record import ProvenanceRecord, StepRecord


@dataclass
class FlywheelContext:
    sequence_id: str
    data: dict = field(default_factory=dict)  # carried between steps
    provenance: ProvenanceRecord = field(default_factory=ProvenanceRecord)
    cache: dict = field(default_factory=dict)  # step_hash -> output dict


@dataclass
class FlywheelStep:
    name: str
    run: Callable[[FlywheelContext], dict]  # mutates/returns step output


# Canonical stage order (TRN §8.1). A pipeline is a list of FlywheelSteps; these names are the
# expected sequence and are validated by the regression gate stage.
CANONICAL_ORDER = (
    "auto_label",
    "adapt",
    "regression_gate",
    "calibrate_renderer",
    "release",
)


def run_flywheel(
    steps: list[FlywheelStep],
    ctx: FlywheelContext,
    *,
    stop_on: Callable[[str, dict], bool] | None = None,
) -> FlywheelContext:
    """Run the DAG. Each step is cached by its input hash; ``stop_on`` can halt early.

    The regression gate stage should set ``output['gate_passed']``; pass a ``stop_on`` that
    halts the loop (no release) when the gate fails — the governing rule is that a model ships
    only if it regresses no prior site.
    """
    for step in steps:
        input_hash = hash_json_obj({"name": step.name, "data": ctx.data})
        if input_hash in ctx.cache:
            output = ctx.cache[input_hash]
        else:
            output = step.run(ctx)
            ctx.cache[input_hash] = output
        ctx.data.update(output)
        ctx.provenance.add(
            StepRecord(
                step=f"flywheel:{step.name}",
                inputs={"input_hash": input_hash},
                outputs={"output_hash": hash_json_obj(output)},
            )
        )
        if stop_on is not None and stop_on(step.name, output):
            break
    return ctx
