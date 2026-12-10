# VELARYA — Mars Terrain-Relative Navigation

One codebase, three environments. Heavy work runs on DGX Spark and cloud H100; this
laptop is for authoring and the CPU unit-test suite only.

| Environment | Role | Install |
|---|---|---|
| **Laptop (macOS, CPU)** | author + unit tests on tiny synthetic data. **No downloads, no training.** | `pip install -e ".[dev]"` |
| **DGX Spark (GB10)** | ingest, geodesy (ISIS/ASP), tiling, most training, FAISS, rendering, flywheel | conda `envs/environment.spark.yml` then `pip install -e ".[spark]"` |
| **Cloud H100** | full-corpus pretrain, ViT-L / DINOv2 | conda `envs/environment.cloud.yml` then `pip install -e ".[cloud]"` |

The active environment is chosen by a Hydra **profile** (`conf/profile/{laptop,spark,cloud}.yaml`),
auto-detected from hardware but always overridable with `profile=<name>` or `VELARYA_PROFILE`.
Capability flags on the profile (`allow_download`, `allow_train`, `has_isis`, `full_corpus`)
gate every verb, so dataset downloads and training are *impossible* on the laptop profile.


## v2 (this folder) — what changed vs `../velarya` (kept untouched as the v1 backup)

v2 retargets the program at its real bottleneck: **metric navigation on real descent imagery**.
Full write-up and results: [docs/V2_PROGRAM.md](docs/V2_PROGRAM.md).

| Plan item | v2 module |
|---|---|
| P0 reproducibility | git repo; all DGX scripts merged into `scripts/`; `velarya.registry` (one JSON record per run, git sha + config + artifact hashes) |
| P0 runtime | `velarya.runtime.TRNNavigator` (error-state INS + χ² gates + FDIR isolation + vision heads); `HeadA(feature_fn=…)` now runs the validated coarse→fine v2 path |
| P1 real benchmark | `velarya.bench` — real M2020 LVS frames vs SPICE truth, true-ENU Jezero map, descent-CK attitude, camera self-calibration on a disjoint fold |
| P2 full-pose Head A | `velarya.geometry` (camera, ray-cast camera-frame rendering) + `velarya.head_a.pose_align` (6-DoF direct alignment, Hessian covariance) |
| P3 matchers | `velarya.matching` (zncc / SIFT / LoFTR / LightGlue / RoMa adapters; bearing-LS and PnP solvers) |
| P4 statistics | `velarya.montecarlo` (campaign on the runtime; vision error model resampled from real-benchmark rows) |
| P5 FM question | `CandidateSearch(embed_fn=…)` ablation + `velarya.flight.compute_budget` |

Run the real benchmark on the DGX: `source marstrn_v2.env && python scripts/v2/run_lvs_benchmark.py`
(see `scripts/v2/`). Laptop gate: `pytest -m "not spark and not cloud"`.

## Paper and demo videos

- Paper: `docs/paper/trn_real_descent_ieee.tex` / `.pdf` (IEEE edition) and `docs/paper/trn_real_descent.tex` (source of
  `docs/paper/paper.html`). Tables: `docs/paper/make_tables.py` (from `results/registry/`). Figures:
  `docs/paper/make_figures.py` (inputs in `results/paper_inputs/`).
- Videos: `demo/v2/navigation_real_{lvs,m2020_rdcam,msl_mardi}.mp4`, real descents replayed through the navigator;
  see [demo/v2/README.md](demo/v2/README.md). Reproduce with `scripts/v2/demo_navigation_real.py --site <site>`.

## Quick start (laptop)

```bash
pip install -e ".[dev]"
pytest -m "not spark and not cloud"   # the laptop CI gate
velarya --help
```

## Layout

See the
package docstrings. Top level: `env/` (gating), `common/` (shared contracts), `fm/` (Mars
Foundation Encoder), `align/` `head_a/` `head_b/` (nav), `synth/` (photometry), `estimator/`,
`flight/` (distillation), and the Spark-side data/infra (`geodesy/ registration/ ingest/
tiling/ manifest/ release/ provenance/ flywheel/`).

## Design principles (enforced in code)

1. Laptop = unit tests only — tiny `nano` configs, in-memory fakes, no import-time downloads.
2. Frozen-vs-trained is a hard line — the FM is frozen after pretraining; only distilled students fly.
3. Covariance is metric and geometry-derived, never from a cosine score.
4. Environment guardrails are config-enforced, not convention.
