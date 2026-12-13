from __future__ import annotations

import torch

from velarya.flight.distill import Distiller
from velarya.flight.latency import assert_budget, assert_deterministic, measure_latency
from velarya.flight.quantize import model_num_params, quantize_dynamic_int8
from velarya.flight.students import CraterStudent, DescentStudent

torch.manual_seed(0)


def test_descent_student_shapes_and_normalized():
    s = DescentStudent(out_dim=32)
    out = s(torch.randn(2, 1, 64, 64))
    assert out.shape == (2, 32)
    assert torch.allclose(out.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_distillation_reduces_loss():
    teacher = DescentStudent(out_dim=16)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = DescentStudent(out_dim=16)
    dist = Distiller(student, lambda x: teacher(x), lr=1e-3)
    batches = [torch.randn(4, 1, 64, 64) for _ in range(15)]
    res = dist.fit(batches)
    assert res.improved


def test_quantize_int8_preserves_output_shape():
    import pytest

    s = DescentStudent(out_dim=16)
    try:
        qs = quantize_dynamic_int8(s)
        out = qs(torch.randn(1, 1, 64, 64))
    except RuntimeError as e:
        if "engine" in str(e).lower():
            pytest.skip("no quantized engine on this platform; validated on Spark/SoC")
        raise
    assert out.shape == (1, 16)


def test_latency_determinism_and_budget():
    s = CraterStudent()
    s.eval()
    sample = torch.randn(1, 1, 64, 64)
    assert_deterministic(s, sample)
    report = measure_latency(s, sample, n_iters=20)
    assert report.p99_ms >= report.p50_ms
    # generous budget for a tiny CNN on CPU; the real budget is set in Phase 0 on the SoC
    assert_budget(report, max_p99_ms=1000.0, n_params=model_num_params(s), max_params=10_000_000)


def test_budget_rejects_oversized_model():
    import pytest

    from velarya.flight.latency import LatencyReport

    rpt = LatencyReport(p50_ms=1.0, p99_ms=2.0, n_iters=10)
    with pytest.raises(AssertionError, match="param count"):
        assert_budget(rpt, max_p99_ms=100.0, n_params=999, max_params=10)


def test_distillation_retains_teacher_and_survives_int8():
    # Distill a flight student to match a frozen descent-encoder teacher, then check the INT8
    # student still matches (quantization error must not destroy the geometric embedding).
    import numpy as np

    from velarya.align.descent_encoder import DescentEncoder
    from velarya.fm.backbone import FMConfig

    cfg = FMConfig.nano()  # pooled dim = 32
    teacher = DescentEncoder(cfg)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    def teach(x):
        return teacher(x, gsd_m=1.0, altitude_m=900.0).pooled

    student = DescentStudent(out_dim=cfg.dim)
    dist = Distiller(student, teach, lr=2e-3)
    g = torch.Generator().manual_seed(0)
    train = [torch.randn(6, 1, 32, 32, generator=g) for _ in range(40)]
    res = dist.fit(train)
    assert res.improved

    # retention on held-out frames: student embedding aligns with the teacher's
    val = torch.randn(16, 1, 32, 32, generator=g)
    student.eval()
    with torch.no_grad():
        cos = torch.nn.functional.cosine_similarity(student(val), teach(val)).mean().item()
    assert cos > 0.9  # distilled student faithfully reproduces the teacher embedding

    # INT8 quantization retains the embedding direction
    try:
        qs = quantize_dynamic_int8(student)
        with torch.no_grad():
            cos_q = torch.nn.functional.cosine_similarity(qs(val), teach(val)).mean().item()
    except RuntimeError as e:
        import pytest

        if "engine" in str(e).lower():
            pytest.skip("no quantized engine on this platform; validated on Spark/SoC")
        raise
    assert cos_q > 0.8  # INT8 error does not wreck the geometric fix
    assert not np.isnan(cos_q)
