"""Flight artifacts — distillation + quantization + deterministic latency (TRN §16.14, §13).

The FM never flies. Teachers = FM + trained heads; students = small fixed-shape nets, distilled
then quantized (INT8/fixed-point), with deterministic latency verified against the Phase-0
budget on the rad-hard target. Only the distilled, quantized, verified students are flight
artifacts.
"""

from velarya.flight.distill import Distiller, DistillResult
from velarya.flight.latency import (
    LatencyReport,
    assert_budget,
    assert_deterministic,
    measure_latency,
)
from velarya.flight.quantize import quantize_dynamic_int8
from velarya.flight.students import CraterStudent, DescentStudent

__all__ = [
    "DescentStudent",
    "CraterStudent",
    "Distiller",
    "DistillResult",
    "quantize_dynamic_int8",
    "LatencyReport",
    "measure_latency",
    "assert_deterministic",
    "assert_budget",
]
