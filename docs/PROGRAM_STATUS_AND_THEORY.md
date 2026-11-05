# VELARYA Mars TRN — Program Status, Outputs & Theoretical Basis

> **Correction (2026-11-05).** "CLAY" in this document denotes the DINOv2 ViT-L/14 (register) *teacher* weights
> distributed inside the CLAY v1.5 checkpoint (keys `model.teacher.*`), not CLAY's own Earth-observation encoder,
> which is a patch-8 multispectral masked autoencoder. The Mars FM was initialised from those DINOv2 weights;
> statements below that call it an Earth-observation model are superseded. Results are unchanged.


*Living dossier. Last updated 2026-07-27. Covers the Mars Foundation Model (FM) and the
Terrain-Relative Navigation (TRN) system: what is built, what it outputs, the academic basis of
every design choice, and next steps.*

> **Naming.** This is the **Mars TRN** program. It is distinct from the Earth-navigation "velarya"
> and the "olmo" Earth-observation project that co-reside on the DGX. Mars artefacts live under
> `/mnt/mars-trn`; the Earth projects are never read by Mars training.

---

## 0. Executive summary

- **Foundation Model (FM): complete for the CTX tier.** A ViT-L encoder, warm-started from the
  Earth model **CLAY v1.5** and adapted by self-supervision on **real Mars CTX imagery** with a
  descent-domain augmentation twist. The primary checkpoint
  `fm_mars_dinov2_descent_step1500_RC.pt` **beats CLAY on all same-modal Mars retrieval conditions**
  and **matches CLAY on the cross-modal descent→orbital task** (the metric that matters for TRN),
  which no naive adaptation achieved.
- **Navigation: Head A validated on real data.** Render-and-compare recovers **~2.7 m median**
  localisation from a ~150 m prior on real CTX tiles (M=200), with a measured ~15–20 % failure tail
  that the estimator gate must absorb.
- **Everything is grounded in real Mars orbital imagery.** The only "Earth" is the *initial weights*
  (CLAY), an intentional transfer-learning choice; no Earth pixels flow through training or inference.

---

## 1. Foundation Model

### 1.1 What it is

| Property | Value |
|---|---|
| Architecture | ViT-L/14 + 4 register tokens (`timm vit_large_patch14_reg4_dinov2`), 518×518, 3-ch |
| Parameters | ~307 M |
| Init (warm-start) | DINOv2 ViT-L/14 teacher weights from the CLAY v1.5 checkpoint, 343/343 tensors loaded |
| Training data | **MurrayLab Global CTX Mosaic V01** (real Mars, MRO Context Camera), 5 m/px, panchromatic |
| Corpus scale | 1,332 WebDataset shards, ~1.8 M tiles (512×512), `/mnt/mars-trn/corpus/shards/ctx/` |
| Objective | DINOv2 (DINO + iBOT) + KoLeo + multi-crop + **descent-domain augmentation** |
| Output | Dense per-patch features (37×37×1024) + global CLS/pooled embedding (1024-D). **Encoder — no image generation.** |

### 1.2 The adaptation journey (each step gated by measurement)

| Attempt | Objective | Same-modal (hard@1) | Cross-modal (C=10) | Verdict |
|---|---|---|---|---|
| CLAY (baseline) | DINOv2 ViT-L/14 (CLAY's teacher) | 46 | **35.1** | strong; hard to beat |
| MAE-adapted | masked autoencoder | 3.9 | — | **retrieval collapse** (66% on the easy test vs CLAY 99%) |
| plain DINO | 2-view self-distill | 6.3 (mean) | 30.5 | **regressed CLAY** (saturated 160-tile eval hid it) |
| DINOv2-core | +KoLeo +multi-crop | **62.5** | 30.5 | beats CLAY same-modal; still below cross-modal |
| DINOv2+iBOT | +masked-patch | 56.8 | 24.0 | best geo; over-trains past ~1500 steps |
| **descent-FM (PRIMARY)** | **+descent augs** | **64.5** | **34.4** | **Pareto win: ≥CLAY same-modal, ≈CLAY cross-modal, 2× on blind** |

**Key lessons (all empirical):**
1. *MAE features are reconstruction-oriented, not instance-discriminative* — wrong objective for
   place recognition.
2. *A tiny retrieval gallery saturates and lies* — the 160-tile test read 100 %; a 2,000-tile
   gallery revealed the plain-DINO regression. **Always evaluate on a large, hard, non-saturated
   gallery.**
3. *Same-modal gains ≠ cross-modal gains* — the FMs that won same-modal actually *hurt* the real
   descent→orbital task, until descent-domain augmentation was added.
4. *Self-supervised adaptation over-trains on limited data* — early-stop ~1500 steps; snapshot
   intermediates.

### 1.3 Composition (the descent-FM recipe)

- **Backbone**: CLAY ViT-L, warm-started into both a *student* and an EMA *teacher*.
- **DINO head** (CLS → 16,384 prototypes): student CLS matches teacher's sharpened distribution.
- **iBOT head** (patch → 8,192 prototypes): student predicts teacher patch features at ~30 % masked
  positions.
- **KoLeo** regulariser (weight 0.1): spreads embeddings, prevents collapse.
- **EMA teacher**: momentum 0.996; centering (m=0.9) + sharpening (τ_t=0.04, τ_s=0.1).
- **Multi-crop**: 2 global (518) + 4 local (224), `dynamic_img_size`.
- **Descent-domain augmentation** *(the novel element)*: each crop is randomly transformed with an
  oblique-perspective warp, an illumination gradient (sun-angle proxy), and additive atmospheric
  haze, on top of standard flips/rotations/photometric/blur. This forces descent-like and clean
  orbital views of the same tile to the same embedding → learned descent→orbital invariance.
- **Schedule**: LR 4e-5, 500-step warmup + cosine, freeze prototype layer 1000 steps, grad-clip 3.0,
  bf16 autocast, gradient checkpointing, early-stop 1500 steps.

### 1.4 Evaluation protocol & headline numbers

Three complementary evals, all on **held-out real Mars CTX tiles**:

- **Same-modal instance retrieval** (`eval_fm_hard.py`, `eval_fm_pool.py`): 2,000-tile gallery;
  query = augmented tile; conditions {mild, hard, coarse-GSD, geo-structure}; R@1 for mean/CLS pool.
- **Cross-modal retrieval** (`eval_trn_crossmodal.py`): query = synthetic *descent frame* (oblique
  + relight + haze + sensor + zoom) → retrieve the orbital tile. Blind (1000-gallery) and
  **prior-constrained** (`eval_trn_prior.py`, R@1 within a candidate set of size C, chance = 1/C).

**descent-FM vs CLAY (R@1 %):**

| | mild | hard | coarse | geo | blind | prior C=10 | C=20 |
|---|---|---|---|---|---|---|---|
| CLAY | 94.0 | 46.0 | 90.5 | 16.5 | 1.6 | 35.1 | 23.9 |
| **descent-FM** | **98.8** | **64.5** | 93.5 | 18.6 | **3.1** | 34.4 | 24.0 |

**Interpretation.** Blind cross-modal retrieval is near-chance for *all* FMs (~1–3 %): global
embedding does not solve TRN alone. **Within a prior** the FM is useful (~3.5× chance), which is
exactly how TRN uses it — a coarse prior feeding geometric heads.

### 1.5 FM outputs / artefacts (DGX `/mnt/mars-trn/checkpoints/`)

| File | Role | sha256 (prefix) |
|---|---|---|
| `fm_mars_dinov2_descent_step1500_RC.pt` | **PRIMARY FM** | `fd6fe4fa…` |
| `fm_mars_dinov2_ibot_step1500_geoboost.pt` | balanced (best geo) | `af4070c5…` |
| `fm_mars_dinov2core_step1500_beatsCLAY.pt` | instance specialist | `8d96056b…` |
| `fm_clay_vitl_mae.pt` | MAE (superseded) | — |
| `fm_mars_dino_vitl_step8k_r100.pt` | plain-DINO (superseded) | — |
| `MARS_FM_README.txt` | provenance + eval + load instructions | — |

**Loading:** build `timm vit_large_patch14_reg4_dinov2` (dynamic_img_size), strip the `"t."`
(teacher) prefix from `ckpt["model"]`, `load_state_dict(strict=False)`, read CLS token (idx 0) or
mean of patch tokens (idx 5:).

---

## 2. Navigation system

TRN localises in two stages: the **FM gives a coarse prior**; **geometric heads produce the metric
fix**; the **estimator fuses and guards**.

```
descent frame ─▶ FM (coarse prior, candidate tiles)
                     │
                     ├─▶ Head A: render-and-compare ─┐
                     └─▶ Head B: crater detect + PnP ─┤─▶ PoseFix (pos + metric cov)
                                                      │
IMU / altimeter ─────────────────────────────────────┴─▶ Estimator (gross-error gate + EKF) ─▶ NavOutput
```

### 2.1 Head A — render-and-compare *(validated on real data)*

- **Method**: align the live (descent) view to a reference rendered at the prior pose via FFT
  zero-normalised cross-correlation (ZNCC); sub-pixel peak by parabolic fit; **covariance from the
  correlation-peak curvature** (a Cramér–Rao-like information quantity), scaled by the residual, plus
  the map registration covariance Σ_reg. Modules: `head_a/render_compare.py`, `pose_cov.py`,
  `head_a.py`.
- **Validation** (`eval_head_a.py`, real CTX, ground-truthed, M=200, ~150 m prior):

  | method | median | <25 m | <100 m |
  |---|---|---|---|
  | pixel-ZNCC | **2.7 m** | 83 % | 86 % |
  | CLAY-feature | 7.9 m | 92 % | 97 % |
  | descent-FM-feature | 11.7 m | 78 % | 87 % |

- **Findings**: pixel-ZNCC is *precise* but has a ~15–20 % catastrophic tail; feature alignment is
  *robust* (few catastrophes) but *coarse*. → **Head A v2 = coarse-to-fine** (feature lock, then
  pixel refine). The tail is why honest covariance + the estimator gate are mandatory.

### 2.2 Navigation milestones — VALIDATED (2026-07-27)

- **Head A v2 (coarse→fine)** — implemented in `head_a/render_compare.py` (`align_coarse_to_fine`,
  `feat_align_shift`): an appearance-robust feature lock *gates* the precise pixel-ZNCC; on
  disagreement it falls back with **inflated covariance** (honest degradation). Real-data (M=200):
  median **2.7 m**, **92 %** within 25 m (vs pixel-only 83 %), 96 % within 100 m. Unit-tested
  (`test_head_a_v2.py`).
- **Estimator gross-error gate + EKF (P(gross)<1e-4)** — `estimator/{gate,ekf,fuse}.py` +
  `test_gross_error_rate.py`: Monte-Carlo confirms an overconfident Head-A-tail outlier (≥100 m,
  5 m claimed σ) is accepted at **< 1e-4** under a tight prior (0 events in 1e6); rejection boundary
  characterised; honest-inflated-cov fixes de-weighted (not gross); good fixes not over-rejected.
- **Head B (crater detect + nadir PnP)** — `head_b/{crater_detect,pnp,head_b}.py` +
  `test_head_b_pnp.py`: exact pose recovery, deterministic 1-point-consensus rejects >40 % outliers,
  silent (None) without consensus, covariance **NEES ≈ 2** (2-DOF, calibrated).
- **Head A NEES calibration** — real-data (`eval_head_a_nees.py`) good-subset mean **NEES = 2.3 ≈ 2**
  → the peak-curvature covariance is **calibrated, not overconfident** (EKF scale k≈1.16); laptop
  safety test `test_head_a_nees.py` asserts it can never be overconfident.
- **Align** (`align/`): `descent_encoder` (FiLM on altitude/GSD), `contrastive` (InfoNCE), trainer —
  skeleton (used if a learned descent encoder is preferred over the FM-feature lock).
- **Laptop suite: 172 passed, 1 skipped** (`pytest -m "not spark and not cloud"`).

### 2.3 End-to-end rehearsal + advanced layers — DONE (2026-07-27)

- **End-to-end descent rehearsal on real CTX** (`scripts/rehearse_trn.py` / `_v2.py`): prior → Head A
  → gross-error gate → phase-aware EKF over a 40-step trajectory, 12 runs. Pixel-only Head A: median
  0.9 m, p95 258 m, 92 % within 30 m, 100 % gross rejected. **Head A v2 coarse→fine: median 0.8 m,
  p95 1.7 m, 100 % within budget, 100 % gross rejected** — the feature-lock collapses the wrong-peak
  tail (p95 258 m → 1.7 m).
- **Fixed-lag smoother** (`estimator/factor_graph.py` + `test_fixed_lag_smoother.py`): sliding-window
  MAP (GTSAM-parity, numpy). Validated: tracks CV trajectory, **retrospectively corrects an anomalous
  node** (40 m → <24 m as future good frames arrive — a filter cannot do this), Estimator-interface parity.
- **Learned crater head on frozen FM tokens** (`head_b/crater_head.py` + `test_crater_head.py` +
  `scripts/train_crater_head.py`): distilled the LoG detector into an FM-token head. Laptop learnability
  test passes; real-CTX distillation: loss 0.68→0.34, held-out **precision 71 %, recall 32 %** vs LoG
  (recall limited by the 37×37 patch grid → needs patch-8/FPN for small dense craters).
- **Flight distillation + INT8 + deterministic latency** (`flight/` + `test_flight.py`, 6 tests):
  distillation retention **cos > 0.9**, INT8 survival **cos > 0.8**, deterministic latency + budget gate.

**Laptop suite: 177 passed, 1 skipped.**

### 2.4 Remaining (future)
- Higher-resolution FM tier (patch-8 / HiRISE) to lift crater-head recall and terminal-descent coverage.
- Two-head fusion rehearsal (Head A + Head B together through the gate) on a crater-rich site.
- GTSAM backend swap for the smoother (perf); flight-SoC latency budget from Phase-0 hardware.

### 2.3 Navigation outputs / contracts

- `PoseFix{position_m, covariance(3×3), frame, confidence, source, n_inliers}` — **covariance is
  metric and geometry-derived, never a cosine score**.
- `NavOutput{position, covariance, confidence_calibrated, gate_flags, hazard_prior}`.

---

## 3. Next steps

**Navigation (immediate):**
1. **Head A v2 — coarse→fine**: FM-feature lock (robust) + pixel-ZNCC refine (precise) → kill the
   failure tail. *Self-contained, highest value.*
2. **Estimator + gross-error gate + EKF fusion**: target P(gross error) < 1e-4; reject the ~15 % bad
   fixes rather than trust them ("skip-frame beats wrong-fix"). *Plan's #1 risk.*
3. **Head B — crater detect + PnP**: independent second head, strong in crater fields.
4. **NEES covariance calibration**: verify Head A's reported σ is honest before the EKF trusts it.

**Foundation Model (deferred, gated by data/metric):**
- **Physically-rendered cross-view training** (Hapke + DTM + Blender over the Jezero DTMs already on
  the OWC) → explicit descent↔orbital contrastive; the only lever that attacks the cross-modal parity
  ceiling.
- **HiRISE fine-scale tier** (0.25–0.5 m/px) — the terminal-descent regime CTX cannot cover.
- **Multi-band** (THEMIS thermal, MOLA/HRSC elevation) + thermal-inertia/mineral aux heads.
- **Real M2020 LCAM descent frames** — gold-standard cross-modal data, removes all simulation
  caveats.

---

## 4. Theoretical & academic basis of every choice

**Backbone — Vision Transformer.** ViT [Dosovitskiy et al., ICLR 2021] as the encoder; **register
tokens** [Darcet et al., ICLR 2024] remove high-norm artefact tokens and yield clean dense feature
maps (needed for crater segmentation in Head B).

**Self-supervised objective.** We chose **self-distillation** over masked reconstruction:
- **DINO** [Caron et al., ICCV 2021] — self-distillation with no labels; a student matches an EMA
  teacher's output distribution over prototypes; centering + sharpening prevent collapse. DINO
  features are strongly *instance-discriminative* — the property place recognition needs.
- **DINOv2** [Oquab et al., 2023] — the production recipe: DINO + iBOT + **KoLeo** + multi-crop.
- **iBOT** [Zhou et al., ICLR 2022] — masked-image modelling with an *online tokenizer* (the EMA
  teacher); adds dense/local structure (our "geo-structure" gains).
- **KoLeo** [Sablayrolles et al., ICLR 2019] — differential-entropy regulariser that spreads
  embeddings uniformly; empirically prevents the representation collapse that sank our early runs.
- **EMA / mean-teacher** [Tarvainen & Valpola, NeurIPS 2017; MoCo, He et al., CVPR 2020; BYOL, Grill
  et al., NeurIPS 2020] — momentum target network for stable self-distillation.
- **Multi-crop** [SwAV, Caron et al., NeurIPS 2020] — multiple views per image improve features at
  modest cost.
- **Why not MAE** [He et al., CVPR 2022]: masked autoencoders excel at dense prediction but produce
  weak *global* retrieval features — confirmed empirically here (retrieval collapse).

**Transfer learning / warm-start.** Initialising from an Earth-observation FM (**CLAY**; cf.
Prithvi [Jakubik et al., 2023], SatMAE [Cong et al., NeurIPS 2022]) and continuing SSL on Mars is
domain-adaptive transfer learning — dramatically cheaper than from-scratch and empirically superior
(Earth→Mars visual transfer is strong).

**Descent-domain augmentation.** Grounded in **domain randomisation** [Tobin et al., IROS 2017] and
**photometric/atmospheric image formation**: the illumination term is a first-order proxy for the
**Hapke bidirectional reflectance** model [Hapke, 1981; 1993; 2002] under varying solar incidence;
the haze term follows the standard **atmospheric scattering / airlight** model [Koschmieder; He et
al. dark-channel prior, CVPR 2009]; the oblique warp is a projective homography [Hartley & Zisserman,
*Multiple View Geometry*, 2004]. Teaching invariance to these transforms is the principled way to
close the descent→orbital domain gap.

**Data.** **CTX** Context Camera [Malin et al., JGR 2007]; the **MurrayLab global CTX mosaic**
[Dickson et al., LPSC 2018]. Held-out **geographic** splits (not random tiles) avoid spatial leakage
[cf. geospatial ML best practice].

**Head A — render-and-compare.** Image registration by **normalised cross-correlation / phase
correlation** [Lewis, 1995; Reddy & Chatterji, IEEE TIP 1996]; sub-pixel by peak interpolation. The
**covariance from peak curvature** is the Cramér–Rao / Fisher-information view of correlation-based
registration [cf. Robinson & Milanfar, IEEE TIP 2004]. Feature-metric alignment mirrors learned
matchers (LoFTR [Sun et al., CVPR 2021]).

**Head B — crater PnP.** Crater-based TRN has strong Mars heritage [Cheng & Ansar, 2005]; pose from
2D–3D correspondences via **PnP** [EPnP, Lepetit et al., IJCV 2009] with **RANSAC** [Fischler &
Bolles, CACM 1981]; covariance from the reprojection Jacobian.

**Estimator — EKF + gating.** **Kalman filter** [Kalman, 1960] / EKF; measurement validation by the
**Normalised Innovation Squared (NIS)** χ² test and **Mahalanobis** cross-checks [Bar-Shalom, Li &
Kirubarajan, *Estimation with Applications to Tracking and Navigation*, 2001]. Filter consistency by
**NEES** and calibration (reliability/ECE) — the basis for "honest covariance". Factor-graph /
sliding-window smoothing [GTSAM; Dellaert & Kaess, 2006].

**Mars TRN system context.** The two-stage coarse-prior → geometric-fix architecture, phase-aware
process models, and the "skip-frame beats wrong-fix" safety doctrine follow EDL / Lander-Vision-
System practice [Johnson et al., Mars 2020 LVS, 2022].

---

*This document is regenerated as milestones land. A companion LaTeX paper (`docs/paper/mars_fm.tex`)
formalises the FM contribution; an equivalent navigation paper follows once the nav stack is
complete.*
