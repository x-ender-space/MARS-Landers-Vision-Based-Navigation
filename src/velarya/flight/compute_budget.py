"""Analytic compute budget per vision fix (plan P5: does the FM earn its place in flight?).

Counts multiply-accumulates analytically (×2 = FLOPs) for the pieces of each pipeline, so the choice
between "FM + heads" and "geometry-only" can be made on cost as well as accuracy. Processor throughputs
are *order-of-magnitude assumptions* (sustained, not peak), supplied by the caller — replace them with
measured numbers from the target board (the plan's flight-HIL item).
"""

from __future__ import annotations

from dataclasses import dataclass


def vit_flops(*, depth: int, dim: int, tokens: int, mlp_ratio: float = 4.0, patch: int = 14, chans: int = 3) -> float:
    """Forward FLOPs of a ViT encoder (attention + MLP + patch embed), ignoring norms/softmax."""
    per_layer = 4 * tokens * dim * dim + 2 * tokens * tokens * dim + 2 * tokens * dim * dim * mlp_ratio
    embed = tokens * patch * patch * chans * dim
    return 2.0 * (depth * per_layer + embed)


def vit_l14_518() -> float:
    return vit_flops(depth=24, dim=1024, tokens=37 * 37 + 5)


def vit_s14_518() -> float:
    return vit_flops(depth=12, dim=384, tokens=37 * 37 + 5)


def render_flops(width: int, height: int, ray_iters: int = 8) -> float:
    """Ray-cast camera-frame render: per pixel ~ (bilinear DEM sample ≈ 12 FLOP + update ≈ 8) per iter."""
    return width * height * (ray_iters * 20 + 40)


def direct_align_flops(n_points: int, channels: int, levels: int, iters: int) -> float:
    """Gauss–Newton pose alignment: per point per iter ≈ project(30) + 2 bilinear(24·C) + J(2×3×6 ≈ 72)
    + JᵀWJ accumulate (6×6×C ≈ 72·C)."""
    per = 30 + 24 * channels + 72 + 72 * channels
    return float(n_points * per * levels * iters)


def feature_flops(width: int, height: int, channels: int) -> float:
    """LCN/gradient channels: a few separable Gaussian passes per channel (~60 FLOP/px/channel)."""
    return width * height * 60.0 * channels


@dataclass
class PipelineCost:
    name: str
    gflops: float
    notes: str = ""


def pipelines(width: int = 512, n_points: int = 3000) -> list[PipelineCost]:
    r = render_flops(width, width)
    pa = direct_align_flops(n_points, 1, 4, 12) + 2 * feature_flops(width, width, 1)
    return [
        PipelineCost("v3 pose-align (geometry only)", (r + pa) / 1e9, "render + LCN + 4-level GN"),
        PipelineCost("v3 pose-align + coarse appearance search (49 cand @1/4 res)",
                     (r + pa + 49 * (render_flops(width // 4, width // 4) + feature_flops(width // 4, width // 4, 1)
                                     + 2 * (width // 4) ** 2 * 10 * 3)) / 1e9, "no learned model"),
        PipelineCost("FM ViT-L/14 embedding (1 frame)", vit_l14_518() / 1e9, "frozen FM, global descriptor"),
        PipelineCost("FM ViT-L/14 coarse search (49 candidates)", 50 * vit_l14_518() / 1e9, "FM ranks candidate renders"),
        PipelineCost("distilled ViT-S/14 (1 frame)", vit_s14_518() / 1e9, "flight student"),
    ]


def budget_table(throughput_gflops: dict[str, float], width: int = 512) -> str:
    """Seconds per fix for each pipeline on each processor (throughputs are caller assumptions)."""
    rows = pipelines(width)
    names = list(throughput_gflops)
    head = f"{'pipeline':62s} {'GFLOP':>9s} " + " ".join(f"{n[:14]:>14s}" for n in names)
    lines = [head]
    for p in rows:
        lines.append(f"{p.name:62s} {p.gflops:9.2f} " + " ".join(f"{p.gflops / throughput_gflops[n]:13.2f}s" for n in names))
    return "\n".join(lines)


# Order-of-magnitude sustained throughputs — ASSUMPTIONS for planning only, not measurements.
ASSUMED_GFLOPS = {
    "rad-hard CPU (RAD750-class)": 0.1,
    "rad-tol. multicore (HPSC-class)": 10.0,
    "COTS SoC (Snapdragon-class)": 50.0,
    "FPGA accel (LVS VCE-class)": 100.0,
    "DGX GB10 (from measured 29.4 ms ViT-L bf16)": 3.46e4,
}
