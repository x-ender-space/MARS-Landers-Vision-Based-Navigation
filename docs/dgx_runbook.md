# DGX / cloud operator runbook

The end-to-end sequence to take VELARYA from a fresh DGX to a signed release. Every step that
moves bytes or trains is gated to Spark/cloud; run `velarya preflight` first to catch
misconfigurations before they cost GPU time.

## 0. Verify locally first (laptop, no data)

```bash
pip install -e ".[dev]"
pytest -m "not spark and not cloud" -q     # 130+ tests, all CPU
velarya rehearse                            # full-stack synthetic descent self-test
velarya plan-corpus sources=ctx_global,mola_megdr,themis_ti   # size the download
```

## 1. DGX setup

```bash
conda env create -f envs/environment.spark.yml && conda activate velarya-spark
pip install -e ".[spark]"
export VELARYA_PROFILE=spark
export VELARYA_DATA=/mnt/nvme/velarya VELARYA_CHECKPOINTS=/mnt/nvme/velarya/ckpt
export VELARYA_MLFLOW=http://localhost:5000
```

## 2. Phase 0 — geodesy + data

```bash
velarya preflight profile=spark                      # sanity-check before downloading
velarya ingest profile=spark                         # ODE/Murray/USGS/PDS adapters (footprint queries)
# geodesy: bundle-adjust to the MOLA control net (ISIS jigsaw / ASP) -> Σ_reg grid
# tiling: raster -> WebDataset tar shards on NVMe at ${VELARYA_DATA}/shards/<source>/
```

## 3. Phase 1 — Foundation Model (warm-started on Spark)

```bash
velarya preflight profile=spark fm=vit_b train.shard_glob='${paths.shard_root}/ctx/*.tar'
# stage the Earth FM (CLAY/Prithvi/SatMAE) weights locally, then:
velarya pretrain-fm profile=spark fm=vit_s train.shard_glob='${paths.shard_root}/ctx/*.tar' train.epochs=10
velarya pretrain-fm profile=spark fm=vit_b train.shard_glob='${paths.shard_root}/ctx/*.tar' train.epochs=30
```

Heavy / large runs burst to cloud:

```bash
# cloud H100: full corpus / ViT-L / DINOv2
conda env create -f envs/environment.cloud.yml && conda activate velarya-cloud
velarya preflight profile=cloud fm=vit_l
velarya pretrain-fm profile=cloud fm=vit_l train.shard_glob='s3://velarya/shards/**/*.tar' train.epochs=100
```

## 4. Phases 2–7 (Spark)

Synthetic data + calibration (round-trip gate must be green first), stage-2 alignment, Head A
/ Head B training, estimator tuning, flight distillation + quantization + latency, then the
flywheel and a signed release. Each is config-driven through the same CLI; see the module docs
and the implementation plan.

## What preflight catches (so DGX time isn't wasted)

- training on spark/cloud with no `train.shard_glob` (nothing to train on) — **blocks**
- ViT-L on Spark (multi-week) — warns, push to cloud
- from-scratch ViT-B/L without `fm.warm_start` — warns (won't converge in reasonable time)
- GPU profile on a machine with no CUDA — warns
- reminders: stage Earth-FM weights; review ESA PSA license terms before redistribution
