# Cloud resource & cost estimate

Two very different runs. The **regional pilot** is cheap and unblocks real-data validation
*without DGX* (cloud provides the storage DGX currently lacks). The **full-corpus pretrain** is
the expensive one — do it once, after the pilot proves the ViT-B recipe.

All figures are order-of-magnitude and provider-agnostic. GPU pricing varies widely: H100
on-demand ≈ $2–3/hr (Lambda/CoreWeave-class) up to ≈ $12/hr (AWS p5); A100 ≈ $1–4/hr; **spot/
preemptible cuts 50–70%**. Storage: block ≈ $0.08–0.10/GB-month, object ≈ $0.02/GB-month.
Ingress (downloading from PDS/USGS) is free; egress is what costs — keep data in-cloud.

---

## A. Regional pilot (Jezero) — do this now

Goal: run the *entire* pipeline on real data at small scale — geodesy → Stage-A round-trip on
a real HiRISE ortho → tiling/shards → warm-started ViT-S/B on the regional corpus → real
calibration (fit renderer to LCAM) → the train-synth/test-real transfer number.

### Storage
| Item | Size |
|---|---|
| CTX tile(s) over Jezero | 1–5 GB |
| HiRISE ortho + DTM (Jezero) + Mars2020 TRN DTM mosaics | 20–40 GB |
| Real LCAM descent frames (nav-relevant) | 1–3 GB |
| MOLA + THEMIS (regional) | ~5 GB |
| Raw subtotal | **~30–80 GB** |
| WebDataset shards (~10–50k tiles) | ~50–100 GB |
| Checkpoints + renders + artifacts | ~5–10 GB |
| **Provision (≈2× for processing headroom)** | **250 GB block volume** |

### Compute
| Stage | Where | Time |
|---|---|---|
| Geodesy bundle-adjust (ISIS `jigsaw`/ASP) | 16–32 vCPU, no GPU | 2–6 h |
| Stage-A albedo + round-trip on real ortho | CPU | <1 h |
| Tiling → shards | CPU | 1–2 h |
| Warm-started **ViT-S** pretrain (regional corpus) | 1× A100/H100 | 2–4 GPU-h |
| Warm-started **ViT-B** pretrain (regional) | 1× H100 | 6–12 GPU-h |
| Calibration loop (fit τ/airlight/BRDF/noise to LCAM) | CPU + few Blender renders | 2–4 h |
| Round-trip gate v2 (Blender OSL parity) + eval | 1× GPU (or CPU) | 1–3 GPU-h |

### Cost (one-time)
| | Low (spot A100) | High (on-demand H100) |
|---|---|---|
| GPU (~10–20 GPU-h) | ~$20 | ~$200 |
| CPU (geodesy, ~1 day) | ~$10 | ~$40 |
| Storage (250 GB, 1 month) | ~$6 (object) | ~$25 (block) |
| **Pilot total** | **~$40** | **~$270** |

Wall-clock ≈ **1–3 days** including setup. This is the highest-value spend: it produces the
first real FM checkpoint, a renderer calibrated to real LCAM frames, and an honest
train-synth/test-real localization number — none of which synthetic data can give you.

**Minimal-instance option:** a single 1×A100 (80 GB) spot box with a 250 GB volume runs
*everything* (geodesy on its CPUs, training on its GPU) for ≈ **$30–80 total**.

---

## B. Full-corpus pretrain — later, after the pilot

Only run this once the pilot confirms ViT-B is the right size and the recipe converges.

### Storage
| Item | Size |
|---|---|
| CTX global mosaic (raw) | 0.5–1 TB |
| HiRISE sampled (local tier) | 1–5 TB |
| HRSC + MOLA + THEMIS | ~0.2 TB |
| Shards (20–40M tiles) | 2–8 TB |
| **Object storage to provision** | **~5–10 TB** (~$100–200/month) |

Stream shards from object storage to instance-local NVMe (no need to hold the whole corpus on
one disk — this is exactly the pattern that sidesteps the DGX local-storage limit).

### Compute — from throughput, not wall-clock guesses

MAE is compute-cheap: with mask ratio 0.75 the encoder processes only ~25% of patches, so
ViT-B MAE runs ≈ **4,000 img/s/GPU on an H100** (often more). Warm-starting means we see a few
passes over the corpus, not hundreds — call it ~200M samples (≈7 passes over ~30M tiles):

```
200M samples ÷ 4,000 img/s ≈ 14 GPU-hours  (single H100)
```

Using 8× GPUs doesn't change total GPU-hours — it just trades money for wall-clock.

| Run | GPU-hours | Wall-clock | Cost (cheap H100 ≈ $2–3/GPU-h) |
|---|---|---|---|
| **ViT-B MAE**, warm-started, full corpus | ~10–30 | ~½ day (1×H100) or ~2–4 h (8×H100) | **~$50–300** (≤~$800 if I/O-bound / more epochs) |
| **ViT-L / DINOv2** (gated by FM eval) | ~150–400 | ~1–3 days | **~$1k–4k** |

### Why DINOv2/ViT-L costs ~40× MAE-ViT-B — and how to slash it

The multiplier is three factors stacked on MAE-ViT-B (not padding — it's the recipe):

| Factor | Why | ~× |
|---|---|---|
| ViT-L vs ViT-B | ~307M vs ~86M params (17.6 → 61.6 GFLOPs/img) | 3.5 |
| No MAE masking speedup | MAE encoder sees 25% of patches; DINO branch + teacher see full sequences | 3–4 |
| Multi-crop | ~10 views/image (2 global + ~8 local) vs MAE's 1 masked forward | 3–4 |

3.5 × 3.5 × 3.5 ≈ **~40×** → the ~$1–4k figure. **Each factor is an optional knob:**

| DINOv2 config | Cost | When |
|---|---|---|
| **Skip it** — MAE-ViT-B clears the eval | **$0** | default; the FM eval decides |
| **ViT-B, warm-started from MAE, 2-view** (`fm=dino_vit_b`) | **~$200–600** | the recommended upgrade — an order of magnitude cheaper |
| ViT-B, warm-started, fuller multi-crop | ~$500–1200 | if dense features still lag |
| ViT-L, DINOv2 (maximal) | ~$1k–4k | only if the eval proves ViT-L is the bottleneck |

The big lever is **`warm_start_from` the MAE checkpoint**: DINOv2 sharpens an already-good
representation, so it needs a few epochs, not a from-scratch run. `velarya preflight` warns if
DINOv2 is configured on ViT-L or without `warm_start_from`.

Plus ~$100–200/month object storage while the corpus lives. Spot pricing ≈ halves compute (the
pretrain job checkpoints, so it survives preemption). A **single H100** does the ViT-B run for
tens of dollars if you don't need the speed of a multi-GPU node.

---

## Recommendation & sequencing

1. **Now:** regional pilot on a single spot GPU + 250 GB volume (~$40–270, 1–3 days). Proves
   the whole stack on real Jezero data and calibrates the renderer — no DGX needed.
2. **Free, in parallel (laptop):** DINOv2 objective, robustness sweeps, Blender shader parity,
   remaining CLI verbs + distillation — so the eventual big run is spent, not wasted.
3. **Later (DGX storage freed OR cloud object store):** the full-corpus ViT-B, then ViT-L/
   DINOv2 only if the FM eval says ViT-B is the bottleneck.

Cost knobs: use **spot/preemptible** (checkpoint often — the pretrain job already checkpoints
with provenance), keep data **in-cloud** (egress is the sneaky cost), and **warm-start** every
model (turns weeks into hours). `velarya plan-corpus sources=...` prints the download size for
any product set before you pull anything.
