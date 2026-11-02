# Foundation-model training runbook (DGX Spark / cloud H100)

Training never runs on the laptop (the `laptop` profile sets `allow_train: false`). Datasets
are downloaded and tiled **on DGX**, not on this machine. The same `velarya pretrain-fm`
entry point scales from a Spark ViT-S/B warm-started run to a cloud-H100 full-corpus / ViT-L
run — only the config changes.

## 0. One-time setup on DGX

```bash
conda env create -f envs/environment.spark.yml && conda activate velarya-spark
pip install -e ".[spark]"
export VELARYA_PROFILE=spark
export VELARYA_DATA=/mnt/nvme/velarya         # NVMe for shard I/O (the SSL bottleneck)
export VELARYA_CHECKPOINTS=/mnt/nvme/velarya/ckpt
export VELARYA_MLFLOW=http://localhost:5000   # self-hosted MLflow on the local network
```

## 1. Get data + build shards (DGX only — gated off the laptop)

```bash
velarya ingest profile=spark        # ODE/Murray/USGS/PDS adapters (Step 8)
# tiling -> WebDataset tar shards on NVMe (Step 8): ${VELARYA_DATA}/shards/ctx/*.tar
```

## 2. Warm-started pretrain on Spark (ViT-S to iterate, ViT-B for production)

```bash
# stage the Earth FM weights (CLAY/Prithvi/SatMAE) locally first, then:
velarya pretrain-fm profile=spark fm=vit_s \
    train.shard_glob='${paths.shard_root}/ctx/*.tar' \
    train.epochs=10 train.batch_size=256

velarya pretrain-fm profile=spark fm=vit_b \
    train.shard_glob='${paths.shard_root}/ctx/*.tar' train.epochs=30
```

Spark uses bf16 + activation checkpointing + gradient accumulation (set in `profile/spark.yaml`).
Memory is not the constraint on GB10; bandwidth is — warm-start is what makes it converge in
days, not weeks.

## 3. Heavy run on cloud H100 (full corpus / ViT-L / DINOv2)

```bash
conda env create -f envs/environment.cloud.yml && conda activate velarya-cloud
pip install -e ".[cloud]"
velarya pretrain-fm profile=cloud fm=vit_l \
    train.shard_glob='s3://velarya/shards/**/*.tar' train.epochs=100
```

The cloud profile reads pre-built shards from object storage (`allow_download: false`),
enables FSDP, and is the only profile allowed to run `full_corpus`.

## What each run produces

- a checkpoint `fm_<size>.pt` + `.meta.json` with the FMConfig and a content hash
  (referable from the signed release manifest);
- MLflow run: resolved config, per-step loss, checkpoint info;
- an `EvalReport` (frozen-kNN recall is the primary metric and the MAE→DINOv2 upgrade gate).

The FM is then **frozen** and consumed by stage-2 alignment + the nav heads; only distilled
students ever fly.
