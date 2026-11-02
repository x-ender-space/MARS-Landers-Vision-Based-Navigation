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
