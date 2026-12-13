"""Deterministic-latency harness + budget assertions (TRN §13).

Flight maturity means: deterministic latency (identical output across runs, no data-dependent
control flow) within a hard ms/params budget set in Phase 0. ``assert_deterministic`` and
``assert_budget`` are the flight-representative acceptance checks; latency timing is wall-clock
on the dev box (the real numbers come from the rad-hard target).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch


@dataclass
class LatencyReport:
    p50_ms: float
    p99_ms: float
    n_iters: int

    @property
    def jitter_ms(self) -> float:
        return self.p99_ms - self.p50_ms


@torch.no_grad()
def measure_latency(model: torch.nn.Module, sample: torch.Tensor, *, n_iters: int = 50) -> LatencyReport:
    model.eval()
    model(sample)  # warm-up
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        model(sample)
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    p50 = times[len(times) // 2]
    p99 = times[min(len(times) - 1, int(0.99 * len(times)))]
    return LatencyReport(p50_ms=p50, p99_ms=p99, n_iters=n_iters)


@torch.no_grad()
def assert_deterministic(model: torch.nn.Module, sample: torch.Tensor) -> None:
    """Identical output bytes across runs (no data-dependent branching / RNG in flight path)."""
    model.eval()
    a = model(sample)
    b = model(sample)
    if not torch.equal(a, b):
        raise AssertionError("flight model is not deterministic across identical inputs")


def assert_budget(
    report: LatencyReport, *, max_p99_ms: float, n_params: int, max_params: int
) -> None:
    """Enforce the Phase-0 hard budget: latency p99 and parameter count."""
    if report.p99_ms > max_p99_ms:
        raise AssertionError(f"latency p99 {report.p99_ms:.2f}ms exceeds budget {max_p99_ms}ms")
    if n_params > max_params:
        raise AssertionError(f"param count {n_params} exceeds budget {max_params}")
