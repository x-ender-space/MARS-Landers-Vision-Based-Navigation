# Data versioning (DVC)

Real data never lives in git. We version it with **DVC** over the content-addressed cache
on Spark NVMe; git holds only the small `.dvc` pointer files and the manifests.

- **Remote:** Spark-local NVMe (`dvc remote add -d spark /mnt/nvme/velarya-dvc`) plus a cold
  mirror. `dvc push`/`pull` move bytes; git moves pointers.
- **Laptop stays pointer-only.** DVC is in the `[spark]` extra, not `[dev]` — the laptop
  never `dvc pull`s the corpus; it works against the tiny synthetic fixtures in
  `velarya.common.testing` (in-memory fixtures; there is no `tests/fixtures` directory).
- **What is tracked:** raw source products, tile sets, WebDataset shards, FAISS indices, FM
  checkpoints. Each is also content-hashed by `velarya.provenance.hashing`, and the hash is
  recorded in the manifest + the signed release bundle so a pointer and its content are
  cross-checkable.
- **Why DVC over lakeFS:** single ingest node (Spark), git-native, laptop pointer-only.

Initialize on Spark:

```bash
dvc init
dvc remote add -d spark /mnt/nvme/velarya-dvc
dvc add .data/shards/ctx_global   # tracks a shard set, writes .dvc pointer to git
```
