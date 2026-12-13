from __future__ import annotations

from velarya.flywheel.loop import FlywheelContext, FlywheelStep, run_flywheel
from velarya.release.bundle import assemble_release, verify_release
from velarya.release.regression import RegressionSite, RegressionSuite

# --- release bundle ----------------------------------------------------------


def test_release_assemble_and_verify(tmp_path):
    a = tmp_path / "fm.pt"
    a.write_bytes(b"weights")
    b = tmp_path / "manifest.parquet"
    b.write_bytes(b"manifest")
    paths = {"fm": str(a), "map_manifest": str(b)}

    bundle = assemble_release("1.0.0", paths, out_dir=str(tmp_path / "rel"))
    assert bundle.bundle_root
    assert (tmp_path / "rel" / "RELEASE.json").exists()
    assert verify_release(bundle, paths)


def test_release_verify_fails_on_tamper(tmp_path):
    a = tmp_path / "fm.pt"
    a.write_bytes(b"weights")
    paths = {"fm": str(a)}
    bundle = assemble_release("1.0.0", paths)
    a.write_bytes(b"tampered")  # change the artifact after signing
    assert not verify_release(bundle, paths)


# --- regression suite --------------------------------------------------------


def test_regression_gate_blocks_on_any_regression():
    # site 1 passes, site 2 regresses -> gate must fail (ship only if NO site regresses)
    suite = RegressionSuite(
        [
            RegressionSite("jezero", 10.0, 1e-4, lambda m: (5.0, 1e-5)),
            RegressionSite("gale", 10.0, 1e-4, lambda m: (25.0, 1e-5)),  # over budget
        ]
    )
    ok, results = suite.gate(candidate=object())
    assert not ok
    assert [r.passed for r in results] == [True, False]


def test_regression_gate_passes_when_all_within_budget():
    suite = RegressionSuite(
        [
            RegressionSite("jezero", 10.0, 1e-4, lambda m: (5.0, 1e-5)),
            RegressionSite("gale", 10.0, 1e-4, lambda m: (8.0, 1e-6)),
        ]
    )
    ok, _ = suite.gate(candidate=object())
    assert ok


# --- flywheel DAG ------------------------------------------------------------


def test_flywheel_runs_in_order_and_caches():
    calls = []

    def mk(name, out):
        def run(ctx):
            calls.append(name)
            return out

        return FlywheelStep(name, run)

    steps = [
        mk("auto_label", {"labeled": True}),
        mk("adapt", {"adapted": True}),
        mk("regression_gate", {"gate_passed": True}),
        mk("calibrate_renderer", {"calibrated": True}),
        mk("release", {"released": True}),
    ]
    ctx = FlywheelContext(sequence_id="SEQ1")
    out = run_flywheel(steps, ctx)
    assert calls == ["auto_label", "adapt", "regression_gate", "calibrate_renderer", "release"]
    assert out.data["released"] is True
    assert len(out.provenance.steps) == 5


def test_flywheel_halts_when_regression_gate_fails():
    def gate_fail(ctx):
        return {"gate_passed": False}

    steps = [
        FlywheelStep("auto_label", lambda c: {"labeled": True}),
        FlywheelStep("adapt", lambda c: {"adapted": True}),
        FlywheelStep("regression_gate", gate_fail),
        FlywheelStep("release", lambda c: {"released": True}),
    ]
    ctx = FlywheelContext(sequence_id="SEQ2")
    out = run_flywheel(
        steps, ctx,
        stop_on=lambda name, o: name == "regression_gate" and not o.get("gate_passed"),
    )
    assert "released" not in out.data  # never released after a failed gate
