"""``velarya`` CLI dispatcher.

Thin argparse front-end over the verb registry. Hydra-style ``key=value`` overrides are
passed through to :func:`velarya.cli.context.load_context`. Verbs that have side effects
assert the profile capability they need, so e.g. ``velarya ingest`` refuses to run on the
laptop profile.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable

from velarya import __version__

VerbFn = Callable[[argparse.Namespace, list[str]], int]


def _verb_info(args: argparse.Namespace, overrides: list[str]) -> int:
    from velarya.cli.context import load_context

    ctx = load_context(overrides)
    caps = ctx.caps
    print(f"velarya {__version__}")
    print(f"profile      : {ctx.profile}")
    print(f"device       : {ctx.cfg.profile.device}")
    print("capabilities :")
    for field in (
        "allow_download",
        "allow_train",
        "has_isis",
        "has_blender",
        "full_corpus",
        "faiss_gpu",
    ):
        print(f"  {field:<14}: {getattr(caps, field)}")
    print(f"data_root    : {ctx.paths.data_root}")
    return 0


def _verb_ingest(args: argparse.Namespace, overrides: list[str]) -> int:
    from velarya.cli.context import load_context
    from velarya.env.profiles import Capability

    ctx = load_context(overrides)
    # Guardrail: this is impossible on the laptop profile (allow_download=false).
    ctx.caps.require(Capability.ALLOW_DOWNLOAD, action="velarya ingest")
    print("ingest: capability granted (stub — real adapters land in Step 8).")
    return 0


def _verb_train(args: argparse.Namespace, overrides: list[str]) -> int:
    from velarya.cli.context import load_context
    from velarya.env.profiles import Capability
    from velarya.fm.backbone import FMConfig
    from velarya.fm.data import get_batches
    from velarya.fm.train import TrainConfig, train_fm

    ctx = load_context(overrides)
    ctx.caps.require(Capability.ALLOW_TRAIN, action="velarya train")

    # A smoke pretrain that exercises the full training code path end-to-end. It uses the
    # fixtures backend so it needs no corpus; the real (scaled) pretrain is driven by config
    # (size, webdataset backend, device, epochs) through the same `train_fm` entry point.
    import torch

    want_cuda = str(ctx.cfg.profile.device) == "cuda"
    device = "cuda" if (want_cuda and torch.cuda.is_available()) else "cpu"
    if want_cuda and device == "cpu":
        print("note: profile requests cuda but none is available — running smoke on cpu")
    batches = get_batches("fixtures", n_batches=4)
    _, state = train_fm(
        FMConfig.nano(), batches, TrainConfig(seed=int(ctx.cfg.run.seed)), device=device
    )
    print(f"train fm: {state.step} steps, final loss {state.losses[-1]:.4f}")
    return 0


def _verb_pretrain_fm(args: argparse.Namespace, overrides: list[str]) -> int:
    from omegaconf import OmegaConf

    from velarya.cli.context import load_context
    from velarya.env.profiles import Capability
    from velarya.fm.pretrain import pretrain_fm, resolve_warm_start_loader

    ctx = load_context(overrides)
    ctx.caps.require(Capability.ALLOW_TRAIN, action="velarya pretrain-fm")

    import torch

    want_cuda = str(ctx.cfg.profile.device) == "cuda"
    device = "cuda" if (want_cuda and torch.cuda.is_available()) else "cpu"

    fm_cfg = OmegaConf.to_container(ctx.cfg.fm, resolve=True)
    train_cfg = OmegaConf.to_container(ctx.cfg.train, resolve=True)
    backend = "webdataset" if train_cfg.get("shard_glob") else "fixtures"
    loader = resolve_warm_start_loader(fm_cfg.get("warm_start"), device) if backend == "webdataset" else None

    result = pretrain_fm(
        fm_cfg=fm_cfg,
        train_cfg=train_cfg,
        paths=ctx.paths,
        profile_name=ctx.profile,
        device=device,
        seed=int(ctx.cfg.run.seed),
        backend=backend,
        warm_start_loader=loader,
        mlflow_log=(device == "cuda"),
    )
    print(f"pretrain-fm: {backend} backend on {device}")
    print(f"  checkpoint : {result.checkpoint_path}")
    print(f"  fm_id      : {result.eval_report.fm_id}")
    print(f"  final loss : {result.final_loss:.4f}")
    return 0


def _verb_rehearse(args: argparse.Namespace, overrides: list[str]) -> int:
    # Laptop-runnable end-to-end self-test: fly the full stack over a synthetic descent and
    # report localization error vs the EDL budget. No data, no GPU, no capability needed.
    from velarya.sim.mission import rehearse

    seed = 0
    budget = 30.0
    for o in overrides:
        if o.startswith("seed="):
            seed = int(o.split("=", 1)[1])
        elif o.startswith("budget="):
            budget = float(o.split("=", 1)[1])

    r = rehearse(seed=seed, budget_3sigma_m=budget)
    print("mission rehearsal (synthetic descent, full runtime loop):")
    print(f"  frames          : {len(r.t)}")
    print(f"  median error    : {r.median_error_m:.2f} m")
    print(f"  p95 error       : {r.p95_error_m:.2f} m")
    print(f"  max error       : {r.max_error_m:.2f} m")
    print(f"  3-sigma budget  : {budget:.1f} m  -> within budget: {r.within_budget}")
    print(f"  mean confidence : {float(r.confidence.mean()):.2f}")
    print(f"  frames two-head : {r.frac_two_head * 100:.0f}%")
    return 0 if r.within_budget else 1


def _verb_preflight(args: argparse.Namespace, overrides: list[str]) -> int:
    from omegaconf import OmegaConf

    from velarya.cli.context import load_context
    from velarya.cli.preflight import has_blocking, preflight_findings

    ctx = load_context(overrides)
    try:
        import torch

        cuda = torch.cuda.is_available()
    except Exception:
        cuda = False

    findings = preflight_findings(
        profile_name=ctx.profile,
        capabilities=OmegaConf.to_container(ctx.cfg.profile.capabilities, resolve=True),
        fm_cfg=OmegaConf.to_container(ctx.cfg.fm, resolve=True),
        train_cfg=OmegaConf.to_container(ctx.cfg.train, resolve=True),
        cuda_available=cuda,
    )
    for x in findings:
        print(f"  [{x.severity.upper()}] {x.message}")
    if has_blocking(findings):
        print("preflight: BLOCKING issues found — fix before launching")
        return 2
    print("preflight: ok to launch")
    return 0


def _verb_plan_corpus(args: argparse.Namespace, overrides: list[str]) -> int:
    # Laptop-safe planning estimate from the source registry (no footprint queries/downloads).
    # `sources=ctx_global,mola_megdr,...` selects products; defaults to the FM global tier.
    from velarya.ingest.registry import SOURCES

    selected = None
    for o in overrides:
        if o.startswith("sources="):
            selected = o.split("=", 1)[1].split(",")
    keys = selected or ["ctx_global", "mola_megdr", "themis_ti"]
    est_gib = {
        "ctx_global": 800, "ctx_rdr": 300, "hirise_rdr": 2000, "hirise_dtm": 40,
        "m2020_trn_ctx_dtm": 5, "m2020_trn_hirise_dtm": 10, "hrsc": 120,
        "mola_megdr": 5, "themis_ti": 20, "crism_mtrdr": 40, "lcam": 3, "mardi": 2,
    }
    total = 0
    print("planned corpus (order-of-magnitude; confirm exact bytes via `velarya ingest` on Spark):")
    for k in keys:
        if k not in SOURCES:
            print(f"  [skip] unknown source {k}")
            continue
        g = est_gib.get(k, 0)
        total += g
        print(f"  {k:<22} ~{g:>5} GiB   {SOURCES[k].license}")
    print(f"  {'TOTAL':<22} ~{total:>5} GiB (~{total / 1024:.1f} TiB) -> size DGX NVMe ~2x this")
    return 0


def _verb_sweep(args: argparse.Namespace, overrides: list[str]) -> int:
    # Robustness sweep of the rehearsal over a regime (CPU, no data).
    from velarya.sim.sweep import sweep_crater_density, sweep_initial_offset

    which = "offset"
    for o in overrides:
        if o.startswith("param="):
            which = o.split("=", 1)[1]
    rep = sweep_initial_offset() if which == "offset" else sweep_crater_density()
    print(f"robustness sweep: {which}")
    print(f"  {'value':>8} {'median_m':>9} {'p95_m':>7} {'budget':>7} {'2head%':>7} {'conf':>5}")
    for p in rep.points:
        print(
            f"  {p.value:>8.1f} {p.median_error_m:>9.2f} {p.p95_error_m:>7.2f} "
            f"{str(p.within_budget):>7} {p.frac_two_head * 100:>6.0f}% {p.mean_confidence:>5.2f}"
        )
    return 0


def _verb_distill(args: argparse.Namespace, overrides: list[str]) -> int:
    # Flight-distillation self-test (CPU): distill a student to match a descent-encoder teacher
    # and report embedding retention + parameter count. The real distillation runs on Spark.
    import torch

    from velarya.align.descent_encoder import DescentEncoder
    from velarya.flight.distill import Distiller
    from velarya.flight.quantize import model_num_params
    from velarya.flight.students import DescentStudent
    from velarya.fm.backbone import FMConfig

    cfg = FMConfig.nano()
    teacher = DescentEncoder(cfg).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = DescentStudent(out_dim=cfg.dim)
    g = torch.Generator().manual_seed(0)
    dist = Distiller(student, lambda x: teacher(x, gsd_m=1.0, altitude_m=900.0).pooled, lr=2e-3)
    dist.fit([torch.randn(6, 1, 32, 32, generator=g) for _ in range(40)])
    val = torch.randn(16, 1, 32, 32, generator=g)
    with torch.no_grad():
        cos = torch.nn.functional.cosine_similarity(
            student(val), teacher(val, gsd_m=1.0, altitude_m=900.0).pooled
        ).mean().item()
    print(f"distill: student params {model_num_params(student)}, teacher-match cos {cos:.3f}")
    return 0


def _verb_release(args: argparse.Namespace, overrides: list[str]) -> int:
    # Assemble + verify a signed release bundle from artifact paths (name:path,...).
    from velarya.release.bundle import assemble_release, verify_release

    arts: dict[str, str] = {}
    for o in overrides:
        if o.startswith("artifacts="):
            for pair in o.split("=", 1)[1].split(","):
                name, path = pair.split(":", 1)
                arts[name] = path
    if not arts:
        print("release: pass artifacts=name:path,... (e.g. fm:./.checkpoints/fm_vit_b.pt)")
        return 1
    bundle = assemble_release("0.1.0", arts)
    ok = verify_release(bundle, arts)
    print(f"release: root {bundle.bundle_root[:16]}… signed={bool(bundle.signature)} verify={ok}")
    return 0 if ok else 1


def _verb_flywheel(args: argparse.Namespace, overrides: list[str]) -> int:
    # Run the self-improvement DAG with stub stages (real stages are Spark-side).
    from velarya.flywheel.loop import FlywheelContext, FlywheelStep, run_flywheel

    stages = ["auto_label", "adapt", "regression_gate", "calibrate_renderer", "release"]

    def _stage(name):
        return FlywheelStep(name, lambda ctx, _n=name: {_n: True})

    steps = [_stage(s) for s in stages]
    ctx = run_flywheel(steps, FlywheelContext(sequence_id="demo"))
    print(f"flywheel: ran {len(ctx.provenance.steps)} stages -> {list(ctx.data)}")
    return 0


def _verb_calibrate(args: argparse.Namespace, overrides: list[str]) -> int:
    # Calibration self-test (CPU): recover haze params from a synthetic 'real' frame. The real
    # loop fits to MARDI/LCAM frames on Spark.
    import numpy as np

    from velarya.synth.atmosphere.descent import AtmoParams, descent_atmosphere
    from velarya.synth.calibration.fit import fit_atmosphere

    rng = np.random.default_rng(0)
    surface = 0.3 + 0.3 * rng.random((48, 48))
    real = descent_atmosphere(surface, 3000.0, AtmoParams(tau_total=0.85, airlight=(0.2,)))
    res = fit_atmosphere(real, surface, 3000.0)
    print(f"calibrate: recovered tau {res.tau_total:.3f} (true 0.85), gap {res.gap:.2e}")
    return 0


def _verb_shardize(args: argparse.Namespace, overrides: list[str]) -> int:
    # Demo: pack synthetic tiles into a WebDataset tar shard (real tiling is on Spark).
    import tempfile

    import numpy as np

    from velarya.tiling.shardize import ShardSample, read_shard, write_shard

    samples = [
        ShardSample(f"T{i}", np.zeros((1, 8, 8), np.float32), {"band_ids": [0], "gsd": 5.0})
        for i in range(4)
    ]
    with tempfile.TemporaryDirectory() as d:
        path = write_shard(samples, f"{d}/000.tar")
        n = len(read_shard(path))
    print(f"shardize: wrote + read back {n} samples (layout matches the FM loader)")
    return 0


VERBS: dict[str, VerbFn] = {
    "info": _verb_info,
    "ingest": _verb_ingest,
    "train": _verb_train,
    "pretrain-fm": _verb_pretrain_fm,
    "rehearse": _verb_rehearse,
    "preflight": _verb_preflight,
    "plan-corpus": _verb_plan_corpus,
    "sweep": _verb_sweep,
    "distill": _verb_distill,
    "release": _verb_release,
    "flywheel": _verb_flywheel,
    "calibrate": _verb_calibrate,
    "shardize": _verb_shardize,
}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="velarya",
        description="Mars VELARYA Terrain-Relative Navigation toolkit.",
    )
    parser.add_argument("--version", action="version", version=f"velarya {__version__}")
    parser.add_argument(
        "verb",
        nargs="?",
        choices=sorted(VERBS),
        help="subcommand to run",
    )
    parser.add_argument(
        "overrides",
        nargs=argparse.REMAINDER,
        help="Hydra key=value config overrides (e.g. profile=spark)",
    )
    ns = parser.parse_args(argv)
    if ns.verb is None:
        parser.print_help()
        return 0
    from velarya.env.profiles import CapabilityError

    try:
        return VERBS[ns.verb](ns, ns.overrides)
    except CapabilityError as exc:
        # A guardrail tripped (e.g. download/train on the laptop). Report cleanly,
        # not as a traceback — this is expected behaviour, not a crash.
        print(f"blocked: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
