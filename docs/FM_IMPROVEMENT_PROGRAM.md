# Mars TRN — Foundation Model & Navigation Improvement Program

> **Correction (2026-11-05).** "CLAY" in this document denotes the DINOv2 ViT-L/14 (register) *teacher* weights
> distributed inside the CLAY v1.5 checkpoint (keys `model.teacher.*`), not CLAY's own Earth-observation encoder,
> which is a patch-8 multispectral masked autoencoder. The Mars FM was initialised from those DINOv2 weights;
> statements below that call it an Earth-observation model are superseded. Results are unchanged.


**Scope.** This document records the "improve the system" work performed on the Mars Terrain-Relative
Navigation (TRN) stack: what was done, the choices made and *why*, the measured results, and a
prioritised roadmap for further improvement. It is a companion to `PROGRAM_STATUS_AND_THEORY.md`
(full stack + academic basis) and consolidates the experiments run on the DGX/OWC (`/mnt/mars-trn`).

All heavy training/eval ran on the DGX (GB10, 128 GB unified memory) against the OWC corpus; the laptop
holds the runnable package + unit tests. No co-tenant project or other laptop data was modified.

---

## 1. Executive summary

The program set out to improve a Mars descent TRN system built on a frozen Foundation Model (FM) prior
plus geometric navigation heads. Five improvement threads and two follow-on integrations were run, each
gated by a purpose-built evaluation. The disciplined outcome:

| # | Thread | Verdict | Headline result |
|---|--------|---------|-----------------|
| 1 | Finer-grid crater head | **Detection win** | 4× best-F1 vs coarse (37→148 grid), +1 ms |
| 2 | SPICE metric ground truth | **Blocker resolved** | per-frame 6-DoF GT validated to landing site; "81%" exposed as region-level, not metric |
| 3 | Dense cross-modal matching | **Partial** | ~3× CLAY blind R@1; not robust for top-1 |
| 4 | Latency / INT8 proxy | **Proxy done** | encoder 29 ms bf16; crater head +1 ms (free) |
| 5 | Multi-site generalisation | **Confirmed** | RC beats CLAY in every region; Jezero not special |
| a | Fine head → Head B | **Phase-specific** | wins at HiRISE scale, regresses CTX; not a blanket swap |
| b | Geometry-verified matcher | **Synthetic-only** | fixes synthetic top-1; **fails on real descent** |
| — | End-to-end capstone | **Not adopted** | phase-aware Head B does **not** improve nominal accuracy; keep LoG |

**The two most valuable outcomes were negative/clarifying, not additive:** (2) built real metric ground
truth and proved the global FM embedding is a *coarse region prior, not a metric localiser*; and the
capstone proved a strong component win (the fine crater head) does **not** become a system win once the
stack already saturates the metric. The single highest-value forward lever is **physically-based descent
rendering (PANGU)** feeding Head A render-and-compare + descent-domain training — it attacks the real
bottleneck (descent realism + geometry) that appearance matching cannot.

---

## 2. System under study (brief)

- **FM (coarse prior):** timm `vit_large_patch14_reg4_dinov2` (ViT-L/14, 4 register tokens, img 518),
  warm-started from the DINOv2 ViT-L/14 teacher weights in the CLAY v1.5 checkpoint and adapted on Mars CTX with the full DINOv2 recipe
  (CLS DINO + iBOT + KoLeo + multi-crop) **plus descent-domain augmentation** (oblique warp, illumination
  gradient, haze). Production checkpoint: `fm_mars_dinov2_descent_step1500_RC.pt` (the "RC").
- **Navigation heads:** Head A (render-and-compare, coarse→fine feature-lock gating pixel-ZNCC),
  Head B (crater detect + nadir PnP), gross-error gate (NIS/χ²/cross-head Mahalanobis, P(gross)<1e-4),
  phase-aware EKF + fixed-lag smoother.
- **Design principle:** the FM supplies a robust *coarse prior*; the geometric heads produce the *metric
  fix* within that prior; the estimator fuses and guards.

---

## 3. Foundation-model lineage and the choices behind it

The FM history is a sequence of corrections, each forced by a better evaluation:

1. **MAE → DINO.** An initial MAE adaptation *degraded* frozen-kNN retrieval (reconstruction features
   aren't instance-discriminative). Switched to DINO self-distillation.
2. **Saturation-artifact correction.** A tiny 160-tile aug-retrieval showed "100% R@1" — an artifact.
   A discriminating 2000-tile hard-gallery eval (`eval_fm_hard.py`/`eval_fm_pool.py`, conditions
   mild/hard-aug/coarse-GSD/geo) revealed unadapted CLAY was actually *better* and the stripped-down DINO
   had mildly collapsed. **Lesson: always evaluate on a large, hard, non-saturated gallery.**
3. **Full DINOv2 recipe.** Re-adapting with KoLeo + multi-crop + strong aug reversed the collapse and beat
   CLAY on every instance-retrieval condition.
4. **iBOT over-training.** DINOv2+iBOT peaks ~step 1500; a 4000-step run degraded it. → early-stop + always
   snapshot intermediates.
5. **Cross-modal correction.** A cross-modal (synthetic descent→orbital) eval showed the same-modal
   "beats-CLAY" FMs were *worse* cross-modal — the adaptation had over-fit to same-modal augs. → gate FM
   work on the cross-modal eval, not same-modal.
6. **Descent-aug re-adaptation (the RC).** Adding oblique/illumination/haze augmentation to the crop
   pipeline produced the Pareto winner: beats CLAY same-modal **and** holds cross-modal. This is the
   production FM.

**Real-data validation.** 86 real Perseverance LVS (LCAM) sol-0 descent frames → retrieve Jezero CTX:
descent-RC **81% top-1** vs CLAY 62% (region-level; hit = any Jezero tile). The descent adaptation helps
on *real* data more than the sim predicted.

**Longer/gated run.** A 4000-step run gated on the real-LVS metric peaked ~step 1000–2000 (≈ RC) and
degraded past that. → kept the RC.

**HiRISE fine-scale tier — built and rejected.** Trained a fine-scale tier warm-started from the RC on
82k HiRISE tiles. Crater recall did **not** improve (dead heat with RC) because the recall cap is
*architectural* (the ViT-L/14 37×37 token grid), not a data problem; and the tier *regressed* the
real-descent skill (81%→41%). → not adopted; RC kept.

---

## 4. The five improvement threads

### #1 — Finer-grid crater head (detection-layer win)

- **Hypothesis.** Crater recall is capped by the FM token grid (37×37, ~14 px cells), not the data.
- **Method.** Compare three heads on frozen-RC features over HiRISE tiles at a **fixed 6 px tolerance**
  (the earlier eval scaled tolerance with grid, which *hid* the effect) with a fair PR-threshold sweep:
  coarse 37×37 (`CraterHead`), fine 148×148 upsampled from features, and **fine-fuse** = fine + a
  raw-image CNN stem (recovers the high-freq detail tokens discard).
- **Choice.** Fixed pixel tolerance + PR sweep (best-F1, recall@precision≥35) — the only fair way to
  compare grids of different resolution.
- **Result.** coarse F1 9 (R@P≥35 = 0%); fine-feat F1 22; **fine-fuse F1 37 (recall 35% / prec 40%,
  R@P≥35 = 35%)** — ~4× the coarse baseline. Latency +1 ms (§#4).
- **Verdict.** The cap is architectural and the fine-fuse decode head fixes it *at the detection layer*.
  Codified as `FineFuseCraterHead` (tested). Whether it helps the *system* is answered by the capstone (§7).
- **Files.** `scripts/eval_crater_fine_vs_coarse.py`; `head_b/crater_head.py::FineFuseCraterHead`.

### #2 — SPICE metric ground truth (blocker resolved; the key clarifying result)

- **Problem.** Real-descent validation was region-level only ("81% top-1" = hit any Jezero tile). Exact-tile
  geolocation had been written off as impossible (LVS metadata lacked per-frame position).
- **Insight.** The LVS filenames carry the spacecraft clock — `ELM_0000_0666952774_666..._N0000001LVS`
  = SCLK 666952774.666 — so per-frame position is recoverable from SPICE.
- **Method.** Installed spiceypy (aarch64); fetched NAIF M2020 kernels (LSK, PCK, SCLK, DE438, and the
  EDL trajectory `m2020_edl_v01.bsp`). The descent trajectory is body **-168031 wrt MARS in J2000/IAU_MARS,
  valid 20:27:50–20:43:49 UTC** (no CK needed; rover -168 needs CK only post-separation). Reconstructed
  sub-spacecraft lon/lat per frame; converted CTX tile centres via the MurrayLab equirectangular
  projection (R = 3 396 190 m); measured great-circle error in metres.
- **Validation.** Reconstructed points converge to **77.451 °E, 18.445 °N = Octavia E. Butler Landing**
  (exact) → chain verified end-to-end; 80/86 frames within the descent window.
- **Result (metric, in metres).** Within a 50 km entry prior with the true tile present 98% of the time:
  **CLAY median 43 km / <2.6 km 14%; descent-RC median 40 km / <2.6 km 2%** — i.e. ≈ chance-within-disk.
- **Verdict.** The celebrated "81%" was **region-level, not metric**. The global FM embedding is a coarse
  region prior, **not** a metric localiser. RC is *worse* than CLAY at exact-tile discrimination
  (invariance↔sharpness trade-off, consistent with the Head-A note to use CLAY-sharp features for the lock).
  Metric position must come from the geometric heads within the prior — never off the global embedding.
  **This is the single most important measurement in the program.**
- **Files.** `scripts/eval_lvs_metric_spice.py`, `eval_lvs_metric_prior.py`; kernels in `/mnt/mars-trn/spice`.

### #3 — Dense cross-modal matching (partial)

- **Hypothesis.** A descent frame is a warped *sub-crop* of a tile; local patch correspondences may survive
  where the global embedding washes out (blind global R@1 ≈ 1–2%).
- **Method.** Dense chamfer over FM patch tokens vs global mean/CLS, plus re-ranking the CLS shortlist;
  synthetic descent, exact-tile GT.
- **Result.** CLAY blind R@1 2.5→7.5 (≈3×); RC median rank 48→27; R@5 up. But RC top-1 flat-to-worse
  (naive chamfer lets low-texture background patches match everything).
- **Verdict.** Local features carry cross-modal signal and reliably improve *shortlist* recall, but naive
  chamfer isn't robust for top-1. Direction confirmed; production form needs geometric verification (→ (b)).
- **Files.** `scripts/eval_crossmodal_dense.py`, `eval_crossmodal_rerank.py`.

### #4 — Latency / INT8 proxy (DGX-GPU, not flight HIL)

- **Method.** Measured FM encoder + fine-fuse head latency on the GB10; attempted INT8 dynamic-quant.
- **Result.** Encoder bs1 fp32 93.5 ms / **bf16 29.4 ms (34 img/s)**; **fine-fuse head +1.0 ms** (free).
  INT8 dynamic-quant unavailable on aarch64 ("unknown architecture"); INT8 cos>0.8 retention already
  validated on the laptop flight tests.
- **Verdict.** The encoder dominates; the #1 head is latency-free. True flight latency needs the target SoC
  (a GB10 is 10–100× faster than rad-hard flight compute) → distilled student + TensorRT INT8. This is a
  proxy, clearly labelled; flight HIL remains genuinely blocked (no target board).
- **Files.** `scripts/eval_latency_proxy.py`.

### #5 — Multi-site generalisation (confirmed)

- **Method.** Same-modal hard-aug instance retrieval broken down by geographically diverse regions
  (equator→polar, spread longitude, incl. Jezero); CLAY vs RC.
- **Result (R@1).** RC beats CLAY in **every** region (mean 55% vs 37%): E000_N00 68/35, E024_N44 63/52,
  E048_N72 (polar) 33/15, E076_N16 (Jezero) 48/38, E120_N08 62/43.
- **Verdict.** The FM generalises globally; **Jezero is mid-pack, not an outlier** → the 81% descent result
  is not inflated by distinctive terrain. Weak spot is **high-latitude/polar** (low-texture frost).
  Caveat: only 5 regions (E180/E240/E300 shards absent from the on-disk corpus); real *cross-site descent*
  data remains Jezero-only (MSL MARDI is ICER-compressed, needs MSL tools).
- **Files.** `scripts/eval_multisite.py`.

---

## 5. The two follow-on integrations

### (a) Fine head into Head B — phase-specific, not a blanket swap

- **Codified.** `FineFuseCraterHead` + `PhaseAwareCraterDetector` added to `head_b/crater_head.py`
  (laptop + DGX) with unit tests (routing + fine-localisation).
- **A/B at CTX scale (5 m/px).** Swapping the fine head into Head B **regresses** it: Head-B fire
  89%→21% (fine live + LoG catalog) and 90%→**0%** (fine both). CTX craters aren't fine-scale features, so
  the fine head starves PnP. Final EKF error unchanged (~1.3–1.6 m; Head A carries the coarse phase).
- **A/B at HiRISE terminal scale (0.25 m/px), self-consistent detectors.** The fine head **wins**:
  p95 tail 57.9→14.4 m (4×), within-5 m budget 84→92%, PnP inliers 18→24, gross 48/48.
- **Verdict.** The #1 gain is **terminal-descent-only**. The right design is a phase-aware Head B
  (LoG coarse → fine at low altitude) — *pending* the end-to-end check (§7).
- **Files.** `scripts/rehearse_two_head_fine.py`, `rehearse_fine_catalog.py`, `rehearse_hirise_terminal.py`.

### (b) Geometry-verified matcher — synthetic win, real-data failure

- **Method.** Upgraded the #3 chamfer to mutual-NN + Lowe ratio + RANSAC affine consistency; inlier count
  as the re-rank score.
- **Synthetic result.** Fixes the RC top-1 weakness chamfer couldn't: RC blind R@1 6.2→8.8; median rank
  30→20; R@5 16→24.
- **Real-data check (the important part).** Re-scored on **real** LVS frames in metres vs SPICE GT: median
  error unchanged (~40 km), fine bins **worse** (CLAY <2.6 km 14%→2%). In synthetic the "descent" is a
  warped crop of the *same* tile, so patches genuinely correspond; real descent shares no patch-level
  appearance with nadir orbital → correspondences spurious → RANSAC finds nothing → rerank ≈ random.
- **Verdict.** The geo-matcher is validated for **same-source/synthetic** retrieval only, **not** real
  descent. Reinforces #2: on real data, appearance matching (global *or* dense) is a coarse prior only.
- **Files.** `scripts/eval_crossmodal_geomatch.py`, `eval_lvs_metric_georerank.py`.

---

## 6. Key engineering lessons (transferable)

1. **Evaluate on hard, non-saturated galleries.** A tiny aug-retrieval said "100%"; the truth was a
   collapse. Every FM decision here flipped at least once when the eval got harder.
2. **Measure the metric you actually care about, in its real units.** "81% top-1" (region) vs "40 km median"
   (metric) are different claims. SPICE ground truth turned an optimistic proxy into an honest number.
3. **A component win is not a system win.** The fine crater head is genuinely 4× better at reading craters,
   yet it does not improve nominal nav accuracy (§7) because the stack already saturates the metric.
   **Gate adoption on end-to-end accuracy, not component metrics.**
4. **Sim-to-real is the silent killer.** Both the descent-FM adaptation and the geo-matcher looked good on
   synthetic descent and under-delivered (matcher) or needed re-validation (FM) on real frames. Physically-
   based rendering (PANGU) is the way to shrink this gap.
5. **Know which lever you're pulling.** The base FM is *second-order* here; the first-order levers are
   descent-domain realism, geometry, and architecture — confirmed repeatedly.

---

## 7. Capstone — end-to-end continuous descent (the adoption gate)

- **Method.** One continuous descent, powered/CTX (5 m/px, alt 2000→350 m) → terminal/HiRISE (0.25 m/px,
  alt 350→50 m), with accumulated position **error carried across the handover** (velocity reset to the
  terminal regime, as an IMU would provide). Three Head-B policies on identical seeds, **+ gross-error
  stress**: LoG-only, fine-only, phase-aware.
- **Result (terminal median / p95 / within-5 m / gross rejected):**
  - **LoG-only 0.16 m / 0.65 m / 100% / 60-60 (BEST)**
  - fine-only 0.82 m / 2.91 m / 100% / 60-60
  - phase-aware 0.60 m / 2.42 m / 100% / 60-60
- **Why the standalone win didn't translate.** The standalone terminal test used a deliberately *loose*
  terminal-only prior; that's where the fine head's extra inliers cut the tail. In the realistic continuous
  descent the terminal phase inherits a well-converged state (~2 m) from the powered phase, so Head A +
  LoG Head B already hit sub-metre and reject all gross errors — **no headroom**, and the fine head's lower
  fire rate (71% vs 100%) makes it marginally worse.
- **Decision (per the "adopt only if it improves accuracy" gate).** **Keep LoG in production Head B.**
  Retain `FineFuseCraterHead`/`PhaseAwareCraterDetector` (tested) only as an **off-nominal robustness
  reserve** for a degraded/loose terminal handover (powered phase failed to converge, no coarse map, Head A
  degraded).
- **Files.** `scripts/rehearse_full_descent.py`.

---

## 8. Artefacts & reproducibility

- **Checkpoints (`/mnt/mars-trn/checkpoints/`):** `fm_mars_dinov2_descent_step1500_RC.pt` (production FM),
  `fm_mars_hirise_tier.pt` (rejected), `fine_crater_head_ctx.pt`, `fine_crater_head_hirise.pt`.
- **SPICE kernels (`/mnt/mars-trn/spice/`):** naif0012.tls, pck00010.tpc,
  m2020_168_sclkscet_refit_v16.tsc, de438s.bsp, m2020_edl_v01.bsp (+ m2020_v04.tf, m2020_struct_v01.bsp).
- **Real descent data:** 86 M2020 LVS PNGs at `/mnt/mars-trn/corpus/raw/m2020_lcam/` (SCLK in filenames).
- **Eval scripts:** all under `/mnt/mars-trn/code/velarya/scripts/` (named above per thread).
- **Package additions (laptop):** `head_b/crater_head.py::{FineFuseCraterHead, PhaseAwareCraterDetector}`
  + `tests/unit/test_crater_head.py` (4 pass).
- **Environment:** `source /mnt/mars-trn/code/velarya/marstrn.env`; SSH pin `-o HostName=192.168.1.84`.

---

## 9. How to further improve the model — prioritised roadmap

Ordered by expected payoff against the bottlenecks the evidence actually identified (metric localisation +
descent realism), not by novelty. The FM backbone itself is second-order and is deliberately low on this
list.

### Tier 1 — attack the metric-localisation bottleneck (highest value)

1. **Physically-based descent rendering (PANGU) as Head A's renderer + training source.**
   PANGU (planetary scene generator, SPICE-driven) renders reference views from real DTMs at any 6-DoF pose
   with correct illumination — exactly what render-and-compare needs, and exactly the descent realism our
   augmentation only proxies. First experiment: render the M2020 descent along the SPICE trajectory from a
   Jezero HiRISE DTM, then (a) re-score Head-A metric error vs SPICE GT using PANGU references, and
   (b) measure the sim-to-real gap of the descent-FM/matcher on PANGU renders vs real LVS. *Licence-gated
   (ESA activity or STAR-Dundee commercial); ground/offline tool, no flight-deployment constraint.*
2. **Learned dense correspondence for metric localisation (Mars LoFTR/DKM), supervised by PANGU.**
   Replace zero-shot patch chamfer with a *trained* descent↔orbital matcher, supervised by the exact pixel
   correspondences PANGU provides (render + known geometry). This directly targets the gap #2 exposed —
   metric position from geometry, learned to be robust to the real cross-modal appearance change. Highest
   ceiling of any single item here.
3. **DTM-conditioned 3-D Head A (full 6-DoF render-and-compare).** Current Head A recovers 2-D translation;
   descent is oblique with attitude changes. Rendering the reference at a hypothesised full pose (via
   PANGU/DTM) enables true pose estimation, not just x/y — the correct way to use a descent camera.

### Tier 2 — close sim-to-real and use the real ground truth we now have

4. **Re-adapt the descent-FM on PANGU renders** (physically-based) instead of warp/gradient/haze proxies.
   The synthetic-vs-real gap that limited (3)/(b) should shrink; re-gate on the real-LVS metric.
5. **Calibrate uncertainty on real data.** With SPICE GT we can now calibrate the FM prior covariance and
   the gross-error gate against *real* descent (previously sim-only) — NEES/ECE on real frames.
6. **Temporal / multi-frame fusion during descent.** Descent is a sequence; optical-flow / mini-SfM across
   consecutive LVS frames constrains relative pose far better than per-frame retrieval, and is independent
   of the appearance-matching ceiling. Strong, self-contained lever.

### Tier 3 — breadth, robustness, deployment

7. **Polar/low-texture robustness** (#5's weak spot): targeted augmentation/data for frost/ice terrain.
8. **More real descent sites.** Process MSL MARDI (needs ICER/MSL tooling) to add Curiosity/Gale as a
   second real cross-modal validation site; removes the Jezero-only caveat.
9. **Patch-8 / hierarchical FM backbone.** A finer token grid would lift dense-feature localisation at the
   representation level (helps crater head + matching). Secondary — the base FM is second-order — but the
   HiRISE corpus is already on disk to train it.
10. **Flight HIL.** Distilled student + TensorRT INT8 on the actual rad-hard SoC; the only way to replace
    the current DGX-GPU latency proxy with a real budget.

### Explicitly *not* recommended

- **Swapping the base FM** (e.g. a different generic/RS foundation model) as a primary lever: the evidence
  shows the base is second-order; the Mars/descent adaptation, architecture, and geometry did the work.
  Worth at most a cheap A/B if open weights are available, not a program investment.
- **Adopting the fine crater head into the nominal terminal Head B**: the capstone shows no accuracy gain;
  keep it only as an off-nominal reserve.

---

## 9a. Open alternatives to PANGU (renderer options)

PANGU is licence-gated (§10). For the visual-descent use case (Head A reference renders + descent training
data + metric eval vs SPICE GT), an **open-source renderer is a viable — arguably preferable — substitute**,
and the repo is already partway there.

| Tool | Open/free | Fit | Notes |
|------|-----------|-----|-------|
| **Blender (Cycles) + Hapke + DTM + SPICE** | Yes | **Best** | Repo already has `synth/render/hapke_shader.py` (Blender OSL Hapke) + `hapke.py` parity mirror + round-trip gate. Import HiRISE DTM, texture with CTX/HiRISE ortho, sun vector + 6-DoF camera from our SPICE chain, render headless on the DGX GPU. We build/validate photometry ourselves. |
| **NVIDIA Isaac Sim / Omniverse** | Yes (our use) | Strong | Photoreal, GPU, runs on the DGX; synthetic-data gen with built-in GT. More setup than Blender. |
| **NASA Ames Stereo Pipeline (ASP)** + **USGS ISIS** | Yes | Complementary | Not renderers — ASP *generates* HiRISE-stereo DTMs to feed Blender; ISIS for planetary image handling. |
| **SurRender** (Airbus) | No (proprietary) | Functional peer | Vision-based space-nav renderer with ESA heritage — closest to PANGU, but licensed, so it does not solve the "free" concern. |

**Trade-off.** PANGU/SurRender ship *validated planetary photometry + heritage*; Blender/Isaac give freedom
and zero licensing but require us to build and validate fidelity. **This now favours the open route**,
because #2 gives us real LVS frames *with* SPICE 6-DoF ground truth — so render-vs-real fidelity is a
*measurable, closeable* number, not an act of faith.

**Recommendation.** Prototype the **Blender + Hapke + HiRISE-DTM + SPICE** renderer as the Head A reference
generator and descent-training source (extends existing repo scaffolding). First milestone: render one
M2020 descent pose from a Jezero HiRISE DTM at its SPICE-derived camera/sun geometry and compare to the
real LVS frame at that timestamp — a single ground-truthed image that quantifies the open pipeline's gap.
This substitutes for Tier-1 item #1 (PANGU) if no licence is obtained, and feeds Tier-1 #2/#3 identically.

**BUILT AND VALIDATED (2026-08-02).** Blender is not installable on the aarch64 DGX (no official build, no
`bpy` wheel, no conda), so the renderer was implemented **GPU-native in torch** — functionally equivalent
(DTM relief + Hapke + SPICE camera/sun → render), and better integrated with the FM/Head A.
`scripts/render_dtm_hapke.py`: loads the official Jezero 1 m HiRISE DTM
(`/mnt/mars-trn/corpus/raw/trn_dtm/JEZ_hirise_soc_006_...1m...tif`), reconstructs the camera (SPICE body
-168031) and sun (SUN vs MARS BARYCENTER — `de438s` lacks the Mars-centre link) at a chosen frame's SCLK,
shades the DTM with the proven Hapke IMSA model (`synth/photometry/hapke.py`, ported to torch), projects
through a pinhole camera, and compares to the real LVS frame. **Result:** at a 2.5 km-AGL frame,
render-vs-real **FM cosine 0.738 vs 0.213** for a random LVS frame — the render reproduces the real
terrain structure (delta escarpment, crater rim, crater positions) with only uniform albedo and an assumed
nadir/70° camera. Saved `render_vs_real.png`. **Gotchas fixed:** SPICE returns km (was mixed with metres →
150 m AGL clamp → empty render); the DTM's DeltaGeoid datum must be anchored across frames to recover AGL;
SUN position must be taken vs MARS BARYCENTER.
**Remaining fidelity gap (enumerated, measurable):** (1) **albedo texture** — add CTX/HiRISE ortho as the
albedo map (biggest visual gap); (2) **illumination** — tune Hapke / add atmospheric scatter (render shows
an opposition hotspot); (3) **camera attitude + intrinsics** — use the LVS CK + true intrinsics for
pixel-level registration (currently nadir/north-up/70° assumed). With these, the renderer becomes Head A's
reference generator (Tier-1 #3) and a physically-based descent-training source (Tier-1 #2/#4).

## 9b. Navigation accuracy validation (consolidated, 2026-08-02)

Comprehensive check that the whole nav stack is accurate.

**Test suite:** `pytest -m "not spark and not cloud"` → **179 passed, 1 skipped, 0 failed** on the laptop.
Covers every nav component: Head A v2 (coarse→fine), Head B PnP, gross-error gate (P(gross)<1e-4),
phase-aware EKF, fixed-lag smoother, crater heads (coarse/fine/router), NEES covariance calibration.
Fixed one flaky *non-nav* FM-pretraining smoke test (`test_dino.py`): it sampled minibatches with the
global RNG (nondeterministic in-suite) and asserted `last < first` on a nano-DINO loss that dips then
drifts up; hardened to deterministic sampling + assert the achieved minimum drops ≥3% below start.

**Metric accuracy (end-to-end rehearsals, real CTX/HiRISE):**
- Two-head v2 (A+B → gate → EKF): median **1.5 m**, p95 2.4 m, 100% within 30 m budget, 100% gross rejected.
- HiRISE terminal (0.25 m/px): median **0.20 m**, p95 (LoG) 0.65 m, 100% gross rejected.
- Full continuous descent (CTX→HiRISE, error carried, +gross stress): terminal median **0.16 m**, p95 0.65 m.
- Head A NEES ≈ 2.0 (calibrated, honest covariance); gross-error rejection 100% across rehearsals.

**Verdict:** navigation metric accuracy is validated and sub-metre in the terminal phase; every component
test passes. The FM prior stays a *coarse* prior (§#2) — metric accuracy comes from the geometric heads,
which the rehearsals confirm.

## 9c. Renderer status and the render→Head A integration (honest, in progress)

- **Ortho albedo (attempted):** adding CTX-shard albedo to the DTM render *lowered* render-vs-real cosine
  (0.698 vs 0.738 uniform) — CTX covered only 38% of the crop (shards don't tile the full region → flat
  median fill + visible tile seams) and CTX's baked illumination double-shadows with the Hapke pass. **Keep
  the uniform shaded-relief render** as Head A's structural reference; proper albedo needs a full,
  illumination-normalised HiRISE ORT (not currently on disk).
- **Render→Head A metric integration (FIXED, working):** a harness renders a descent view from the DTM at
  true pose and a reference at the EKF-prior pose, then aligns with `align_coarse_to_fine` →
  corrected position vs SPICE-consistent truth, in metres. The first version gave 175 m; a controlled-offset
  probe isolated **three harness issues (not a capability gap)**: (a) **Y-sign** — the render flips image y
  (`v = IMG/2 − y/GSD`), so world +Y shows as −y image shift → negate the y-component; (b) **X-collapse** —
  the Hapke opposition **hotspot is a fixed-position bright band that pinned the pixel-ZNCC in x** → fix by
  **high-passing** the render before alignment (remove smooth illumination, keep terrain edges); (c) a **~9%
  scale bias** from computing GSD off the 1.1× crop margin instead of the true projected GSD
  (`2·AGL·tan(FOV/2)/IMG`). After all three: convention sanity recovers cleanly (100 m offset → 99 m est).
  **Descent-localization accuracy (`render_descent_accuracy.py`, prior scaled to a converging EKF ~0.12×
  footprint):** at 1.2–3 km AGL **median ≈ 1 m, >90% within 3 m, 100% within 10 m**; below ~600 m the
  shaded-relief render-and-compare degrades and turns high-variance (small footprint → few distinctive
  features), which is exactly why the phase-aware design hands terminal descent to crater-PnP on real HiRISE
  texture (that path hit 0.20 m median in §5a's terminal rehearsal) or to optical flow. Scripts:
  `render_dtm_hapke.py`, `render_dtm_albedo.py`, `render_headA_metric.py`, `render_descent_accuracy.py`,
  `diag_align.py` (not retained in the repository).

## 9d. IMU-aided inertial navigation (built 2026-08-02)

The estimator was position-velocity with a constant-velocity process model — no true inertial propagation.
Added `estimator/ins.py` `ErrorStateINS`: a **15-error-state aided INS** (position, velocity, attitude
quaternion, accel bias, gyro bias) with **strapdown IMU propagation** (accelerometer + gyro) corrected by
vision position fixes, altimeter, and **velocity** measurements (Doppler radar / optical flow). Joseph-form
updates + covariance conditioning. Tests `test_ins.py` (noise-free propagation exact; vision-aided >10× the
dead-reckoning accuracy and observes the accel bias; velocity update reduces velocity error). Full suite
**182 passed / 1 skipped / 0 failed**.

**Descent demo (`scripts/rehearse_ins_descent.py`, 3 km→50 m, 100 Hz IMU, 1 Hz vision, 10 Hz alt, 5 Hz
Doppler, 8 seeds), horizontal error:**

| config | 3000 m | 1000 m | 600 m | touchdown |
|---|---|---|---|---|
| IMU-only (dead reckon) | 24 m | 289 m | 566 m | **1460 m** |
| IMU + vision + alt + Doppler | 1.2 m | 0.2 m | 0.3 m | **0.3 m** |
| IMU + vision **drops <600 m** + alt + Doppler | 1.2 m | 0.2 m | 0.3 m | **0.4 m** |

**Two conclusions:** (1) fusing IMU with vision takes dead-reckoning's 1.5 km drift to **0.3 m sub-metre
touchdown**; (2) the IMU + Doppler + altimeter **carry the terminal phase** — after vision drops at 600 m
(where render-and-compare degrades, §9c) the touchdown error is still 0.4 m. Inertial fusion *solves* the
low-altitude localization gap.

**Observability finding (drives §9e):** with position-only aiding, **attitude-yaw and gyro bias are weakly
observable** (their covariance grows unbounded → had to be capped). Velocity aiding improves it; full
attitude accuracy needs an attitude sensor. This matters directly for *pointing at a target*.

## 9e. What's missing for precision landing at a specific target

Navigation answers *where am I*; landing a lander **on a chosen target** needs four more things, none yet
in the stack:

1. **Attitude determination** (star tracker / sun sensor + the gyro now in the INS). The INS showed
   attitude-yaw is weakly observable from position alone — you cannot reliably *point* without an attitude
   reference. This is the top gap for target pointing.
2. **Velocimetry** (Doppler radar altimeter / optical flow) — now consumed by the INS (`update_velocity`),
   but the sensor + its terminal-phase model still need to be specified. Essential for both control and
   observability, and for the terminal phase where absolute nav is weak.
3. **Hazard Detection & Avoidance (HDA)** — to land *safely* at the target you must detect rocks/slopes and
   divert if the target cell is unsafe. Slope comes from the DTM we already have; rock/hazard detection
   from the descent imagery is a new head. Without HDA "hit the target" can mean "hit a boulder."
4. **Guidance / divert law** — nav gives the state; targeting needs the *maneuver* to reach the target
   (fuel-limited divert to the aimpoint, or to the nearest safe cell from HDA). This is a GN&C layer above
   navigation, plus a **landing-ellipse / target-relative error** budget in the georeferenced (SPICE + map)
   frame we already have.

Summary: navigation is *necessary but not sufficient* for precision targeting. The near-term build order is
attitude sensing (unblocks pointing) → HDA from the DTM+descent imagery (unblocks safe targeting) →
guidance/divert (closes the loop to the aimpoint).

## 9f. Precision-landing suite (built 2026-08-02) — modular `landing/` package

To land a lander on a *chosen target* (not just know where it is), added a **modular** `velarya.landing`
package — every component is standalone (pure numpy, reuses only what it explicitly imports) and separately
tested, and they compose into a closed-loop GN&C demo. Full suite **197 passed / 1 skipped / 0 failed**.

- **`landing/hazard.py` — HDA.** `slope_map`, `roughness_map` → `hazard_map` (slope OR roughness → unsafe),
  `clearance_map`, `safe_sites` (footprint-fitting landing cells), `select_landing_site` (nearest safe cell
  = minimal divert), `image_hazard` (rock-edge + shadow cue from descent imagery when no DTM). Tests:
  `test_hazard.py` (4). **Real-DTM demo** `scripts/hda_jezero_dtm.py` on the Jezero 1 m DTM: the actual
  landing site is flagged **safe** (region slope 3.6° mean / 9.2° p95, 0.7% unsafe, 128.8 m clearance);
  crater rims, the delta escarpment and dune fields correctly flag hazardous (`hda_jezero.png`).
- **`landing/attitude.py` + INS updates.** `triad` (deterministic 2-vector attitude), `SunSensor`,
  `StarTracker` models; `ErrorStateINS.update_sun` / `update_attitude` make attitude (incl. yaw) observable
  — the gap the INS surfaced. Tests: `test_attitude.py` (4), incl. the honest finding that a *single* sun
  vector observes only 2 of 3 DOF (needs a star tracker / second vector for full pointing).
- **`landing/velocimetry.py`.** `optical_flow_velocity` (reuses the Head-A ZNCC align → metric velocity
  from consecutive frames) and `doppler_velocity` (multi-beam Janus radar LS) → velocity fixes for the INS.
  Tests: `test_velocimetry.py` (3).
- **`landing/guidance.py`.** `zem_zev_accel` (optimal soft-landing divert law), `landing_ellipse`
  (3σ from nav cov), `target_miss`, `choose_aimpoint` (HDA-aware retarget: target if safe, else nearest
  safe *reachable* site). Tests: `test_guidance.py` (4).

**Capstone (`scripts/rehearse_precision_landing.py`)** — closed-loop descent composing all of the above:
target placed on a boulder field → **HDA diverts to the nearest safe ground (28 m)** → INS fuses IMU +
vision (drops <600 m) + Doppler + sun + star → **ZEM/ZEV guidance flies the nav estimate** to the aimpoint.
Result (mean of 8): **control miss to aimpoint 0.35 m, nav error 0.18 m, attitude 0.03°, 3σ landing ellipse
0.9 m**. End-to-end precision landing on a chosen safe target, sub-metre.

This closes the §9e gap list: attitude sensing, velocimetry, HDA, and guidance/divert are all built,
tested, and integrated; navigation is now embedded in a full precision-landing GN&C loop.

- **`landing/propulsion.py`.** Fuel + throttle model: commanded thrust-accel → *delivered* accel under
  [throttle_min, throttle_max]·thrust_max, mass depletion per Isp (mass flow = F/(Isp·g0)), Tsiolkovsky
  `dv_remaining_ms`; flags throttle saturation and fuel depletion. Tests: `test_propulsion.py` (4).

## 9g. High-fidelity descent with REAL render vision + fuel/throttle (DGX, 2026-08-02)

`scripts/render_precision_landing.py` — the full closed loop on the DGX with the actual physics, not
simulated vision: 6-DoF inertial truth; **vision = real render-and-compare** (render the live view at the
true pose and a reference at the nav-estimate pose from the Jezero HiRISE DTM, high-pass + `align_coarse_to_fine`
→ position fix); IMU strapdown ESKF; Doppler + altimeter + sun + star; HDA on the real DTM; ZEM/ZEV guidance
→ **fuel/throttle propulsion** (mass-varying) → truth. Descent 2400 m AGL → touchdown.

**Result:** HDA confirms the Jezero site safe (0.7% unsafe, 129 m clearance); **control miss 0.99 m,
nav error 1.14 m** (61 real render-and-compare vision fixes), attitude 0.03°, 3σ ellipse 0.8 m; **fuel used
212/430 kg (49%), Δv 390 m/s remaining, mean throttle 0.37, 0% saturated.** The ~1 m nav error (vs the
0.18 m of the idealized-vision capstone) is the honest cost of *real* physically-based vision at its
measured accuracy — still sub-1.2 m to touchdown with ~half the propellant to spare. Full descent
navigation/localization, inertial + real vision + fuel-limited guidance, end to end.

## 9h. Program status summary (2026-08-02)

Everything built/validated in this program, end to end:

- **FM**: descent-adapted DINOv2 RC is the production coarse prior (beats CLAY same-modal, holds cross-modal,
  81% region-level on real LVS). HiRISE fine-scale tier evaluated and **rejected** (cap is architectural).
- **Metric truth (#2)**: SPICE per-frame ground truth for real M2020 descent — proved the global FM is a
  *region* prior (~40 km in-prior), not a metric localiser.
- **Navigation**: Head A v2 (coarse→fine), Head B PnP, gross-error gate (P(gross)<1e-4), phase-aware EKF,
  fixed-lag smoother, and a new **IMU-aided error-state INS** (attitude + biases, strapdown).
- **Renderer**: GPU DTM+Hapke+SPICE (Blender-equivalent for aarch64), render-vs-real FM cosine 0.738;
  render-and-compare localizes to **~1 m at 1.2–3 km AGL** (fixed Y-sign/hotspot/GSD bugs).
- **Precision landing** (modular `landing/`): HDA (slope/roughness/safe-site + real-Jezero-DTM demo),
  attitude (TRIAD + sun/star, fixes yaw observability), velocimetry (optical-flow + Doppler), guidance
  (ZEM/ZEV + HDA-aware divert + landing ellipse), propulsion (fuel/throttle/Isp).
- **Capstones**: two-head 1.5 m; HiRISE terminal 0.20 m; full descent 0.16 m; precision landing (idealized
  vision) 0.35 m; **high-fidelity descent with REAL render vision + fuel/throttle 0.99 m control miss / 1.14 m
  nav / 49% fuel used**.
- **Tests**: 201 passed / 1 skipped / 0 failed.

## 9i. Next-step plan (prioritized)

**Tier A — close the vision fidelity + accuracy loop (highest value):**
1. **LVS camera intrinsics + attitude via the SPICE CK** → pixel-accurate render-and-compare registration
   (removes the nadir/70°/north-up assumptions; should push nav error below 1 m with real vision).
2. **Ortho-albedo in the renderer** — a full illumination-normalised HiRISE ORT (not the partial CTX
   shards) → higher render-vs-real fidelity, usable as a textured Head-A reference.
3. **Learned dense cross-modal matcher** (Mars LoFTR/DKM) supervised by rendered↔orbital pairs → robust
   metric vision that transfers to real descent (the §9c/#3 direction, done properly).

**Tier B — statistical validation & robustness:**
4. **Monte-Carlo dispersions** (initial state, IMU grade, winds, sensor dropouts, lighting) → a real
   *landing-ellipse statistic* (P50/P99 miss, fuel 99th-percentile) instead of single runs.
5. **FDIR** — fault detection/isolation for sensor dropouts and gross vision fixes inside the loop.
6. **Polar / low-texture sites** — extend HDA + vision to the weak regions #5 flagged.

**Tier C — flight readiness:**
7. **Flight HIL** — distilled student + TensorRT INT8 on the target rad-hard SoC (replace the DGX-GPU proxy).
8. **Real-descent metric validation** — extend #2: SPICE-register real LVS frames and score the full
   render-and-compare + INS loop against them.
9. **GTSAM / factor-graph backend** for the estimator (smoothing over the descent window).

**Tier D — mission integration:**
10. **Multi-site** beyond Jezero (other HiRISE DTMs) — generalise HDA + nav + landing.
11. **PANGU or Blender-photometry cross-validation** of the renderer against a validated planetary renderer.

## 9j. Full-EDL navigation chain — Phase 1 (2026-10-25), addressing the ESA/TEB technical findings

The ESA TEB report on the FORGE proposal (overall 48; Criterion 2 "understanding/programme" at 50% weight
= the decisive weakness) flagged the GNC/sensor-fusion architecture, the IMU+RDA+altimeter+MARCONI
integration, the EDL simulation facility, and in-house FM analysis as missing/unproven. Most were already
answered by §9a–9i; Phase 1 closes the remaining technical gaps with a **full entry-to-touchdown nav chain**.

**Sensors clarified (from the literature):**
- **MARCONI** is NOT an onboard sensor — it is ESA's planned Mars relay/nav constellation (LightShip-class
  beacons, ~6000 km orbits) broadcasting a GNSS-like signal → one-way ranging, available only AFTER entry
  blackout, ~100 m horizontal (→~10 m fused with IMU + laser altimeter).
- **RDA** = Ka-band Radar Doppler Altimeter (ExoMars/Schiaparelli heritage): velocity + altitude, on after
  front-shield release, TRN from ~2 km. The Schiaparelli crash was **IMU saturation** feeding bad data →
  FDIR is mandatory.

**New modular components (all in `landing/`, each standalone + tested):**
- `atmosphere.py` — NASA-Glenn Mars atmosphere (density/pressure/temperature/speed-of-sound, Mach).
- `entry.py` — 3-DoF entry+parachute trajectory generator: 125 km/5500 m/s → chute at ~6.7 km/Mach 2 →
  2 km/~104 m/s powered handover. *The main "where we stopped" gap — the full EDL profile.*
- `radio_nav.py` — **MARCONI** constellation: beacon visibility, one-way pseudoranges (common clock/
  ephemeris bias), Gauss-Newton multilateration. Honest finding: a near-overhead constellation has good
  HORIZONTAL (~100 m) but poor VERTICAL geometry (VDOP + bias correlation) → **altitude from the altimeter**,
  the real architecture. INS gains `update_range` (per-beacon pseudorange).
- `rda.py` — Ka-band RDA (altitude + Janus-beam Doppler velocity, 7 km activation, range-dependent noise).
- `phases.py` — EDL phase sequencer + sensor schedule (entry **blackout** 90→40 km = IMU-only; MARCONI
  post-blackout; RDA/altimeter < 7 km; vision TRN 250 m–4 km; sun/star post-entry).
- `fdir.py` — fault detection/isolation: `imu_saturated` (the Schiaparelli mode), `nis_gate` (chi-square
  innovation gate), `SensorHealth` (consecutive-reject isolation → graceful degradation).
- Tests: `test_entry.py` (3), `test_edl_sensors.py` (8) — all pass.

**Full-EDL capstone (`scripts/rehearse_full_edl.py`)** — entry→parachute→powered→terminal→touchdown, one
continuous chain, phase-scheduled sensor fusion + FDIR, horizontal nav error by phase (mean of 6):

| phase | altitude | horiz nav error |
|---|---|---|
| entry start | 124.7 km | 643 m |
| blackout exit | 39.9 km | 530 m (IMU-only through blackout) |
| parachute | 6.7 km | 153 m (**MARCONI** after blackout) |
| RDA on | 7 km | 81 m |
| vision band | 4 km | 100 m |
| **touchdown** | 2 m | **0.5 m** |

Bug fixed en route: the INS covariance cap (1e4 m²) made the filter overconfident through blackout so it
*rejected* the correct MARCONI recovery fix — raised to 1e9 so uncertainty can legitimately grow IMU-only
and the recovery fix is accepted.

**Renderer / verification (no PANGU needed):** open alternatives are **SISPO** and **CORTO** (both
Blender-based, open-source; SISPO lacks a regolith BRDF, which our Hapke renderer has) + real M2020 LVS as
the gold-standard independent validation. PANGU is free only on ESA projects; otherwise a paid STAR-Dundee
licence (price on request) — so the open path stands.

**Data availability (public — not blocked by Berlin):** the **UCLA/GALE Mars DEM Archive** (PDS DOI
10.17189/ervc-mr85, GitHub GALE-Lab/Mars_DEMs) provides **1,354 HiRISE DEMs + 1,354 overlapping CTX DEMs +
orthoimages** (the ortho albedo our renderer was missing); HiRISE/CTX DTMs via PDS/USGS/MarsSI; HRSC global
DEM via ESA PSA; M2020 LVS raw images + NAIF SPICE kernels are public. FU Berlin adds expertise + near-real-
time single-image DTM, not exclusive data.

## 9k. Monte-Carlo dispersion campaign — the "simulated 1000×" flight-credibility evidence

`scripts/montecarlo_edl.py` runs the full powered+terminal descent GN&C — ESKF INS (strapdown IMU) +
RDA velocity/altitude + vision TRN + MARCONI horizontal + altimeter, with FDIR (IMU-saturation gate,
chi-square NIS gating, consecutive-reject isolation), HDA-aware aimpoint retarget, ZEM/ZEV guidance
with a terminal constant-velocity phase, and fuel/throttle-limited propulsion — over **1000 dispersed
trials**. Dispersions each trial: handover state (entry/parachute nav error ±120 m, velocity, altitude
2 km ±80 m), IMU grade (15 % degraded ×3 noise), fuel ±10 %, Isp ±2 %, winds/disturbance, vision noise
(own-calibrated-camera σ≈2 m) **+ 5 % whole-trial vision outage**, 10 % MARCONI unavailability, 2 %
RDA/altimeter dropout, and **30 % of targets on a hazard → HDA divert**. Result (N=1000, ~91 s on laptop):

| metric | value |
|---|---|
| **success rate** (soft touchdown < 50 m of aimpoint, fuel > 0) | **98.8 %** |
| landing ellipse, **vision available** (954 trials) | **P50 0.9 m · P90 1.8 m · P99 3.4 m** |
| landing ellipse, all trials incl. vision-outage | P50 0.9 m · P90 2.2 m · P99 31.9 m |
| touchdown speed (soft gate < 3 m/s) | P50 1.18 m/s · P99 2.45 m/s |
| nav error at touchdown | P50 0.7 m · P99 31.6 m |
| fuel remaining | P50 52 % · P1-worst 43 % · min 33 % |
| robustness — 46 vision-outage trials | 87 % success, P90 miss 65 m (INS+MARCONI only) |
| robustness — 155 degraded-IMU trials | 100 % success |
| failures (12/1000) | 6 miss>budget, 5 hard-touchdown, 1 no-land, 0 fuel-abort |

**Reading.** With the vision TRN available the system puts the lander inside a **sub-4 m (P99) ellipse** —
the number that answers "can this go on a lander." The P99/max tail in the all-trials column is driven
entirely by the deliberate vision-outage trials: without TRN the INS+MARCONI solution still lands softly
but with tens-of-metres miss — correct, graceful degradation rather than loss of vehicle. No trial ran
out of fuel (worst-case 43 % margin). Pure-numpy, laptop-reproducible; result saved to
`results/montecarlo_edl_1000.txt`.

## 9l. Renderer v1.3 — native 25 cm HiRISE-ortho albedo (cross-modal gap)

`scripts/render_dtm_hirise_albedo.py` replaces the v1.2 ~6 m CTX albedo mosaic with the native **25 cm
HiRISE orthoimage** (`JEZ_hirise_soc_006_orthoMosaic_25cm.tif`), which shares the DTM's Eqc/metre CRS
(ESRI:103885) so it samples **exactly** onto the render grid (no reprojection). Composited as
`Hapke(w,µ0,µ,g) · (0.3 + 1.4·albedo)` with SPICE camera/sun, then scored by FM cosine against the real
M2020 LVS frame at the matching altitude. 100 % albedo coverage over the crop:

| AGL | FM cosine(render, **real LVS**) | random baseline |
|---|---|---|
| 1226 m | 0.764 | 0.180 |
| 2537 m | 0.813 | 0.213 |
| 4051 m | 0.833 | 0.264 |

vs **v1.1 uniform albedo 0.738**. The higher-resolution texture improves render-vs-real similarity across
the whole descent band. **Independent verification renderer:** SISPO/CORTO both require Blender, which has
no aarch64 build for the GB10, so neither runs on this DGX; the stronger independent check we already use
is the **86 real M2020 LVS flight frames** (the scores above are render-vs-*real*, not render-vs-render) —
gold-standard, not a second synthetic. An x86+Blender box would be needed only to add SISPO/CORTO later.

## 9m. Renderer v1.4 — true 3D cast shadows + procedural rocks (do we need Blender? No)

Two capabilities a full 3D renderer (Blender/PANGU) is usually wanted for were added **in torch on the
aarch64 DGX**, keeping the Hapke regolith BRDF advantage and real-LVS validation:

- **Sun cast-shadow ray-march** (`cast_shadow_torch` in `render_dtm_hirise_albedo.py`, `--shadows`): the
  descent renderer previously had z-buffer *occlusion* but not sun self-shadowing. At M2020's high-sun
  geometry cast-shadow coverage is ~0 % (Jezero is gently sloped — correctly nothing to shadow), so the
  render-vs-real FM cosine is unchanged (0.808–0.832); the capability matters at low sun and around rocks.
- **Procedural 3D hazard scenes** (`render_hazard_scene.py`): injects a rock size-frequency population
  (hemispheres, 0.25–2 m) onto a real Jezero DTM crop upsampled to 0.25 m, renders nadir Hapke + cast
  shadows at a low sun (25°), then runs `landing.hazard` and measures detection. Result (160 m crop, 400
  rocks): **rock-detection recall 97.7 %**, off-rock false-positive 3.97 %, cast-shadow coverage 1.5 %,
  10 safe sites (best clearance 17.4 m). Visuals: `render_hazard_scene.png` (render|hazard),
  `render_hazard_sites.png`. This closes LAND-01 ← VER-01: 3D rock+shadow scenes → HDA → safe-site select,
  entirely without Blender.

**Verdict on Blender/PANGU:** not needed. Our renderer already does the 3D work (relief geometry, Hapke
BRDF, ortho albedo, SPICE geometry, z-buffer occlusion, ray-marched cast shadows, discrete rocks) and is
validated against *real* flight imagery. Blender/PANGU would add a second (slower) code path and neither
runs on the GB10's aarch64; the only thing still worth an x86+Blender box is an optional independent
cross-render (VER-03), for which the 86 real LVS frames are already the stronger check.

## 9n. Capabilities demo kit (`demo/`)

Visual demonstration generated on the DGX from real data (Jezero DTM, 25 cm ortho, NAIF SPICE, real M2020
LVS frames) and the package GN&C — nothing mocked. Five pieces, stitched into `capabilities_reel.mp4` (~62 s):

- **`demo_descent_flythrough.py`** → our render (left) vs real M2020 LVS (right) at every descent pose,
  11 km→172 m: same terrain frame-by-frame (render built by our torch Hapke renderer, not stock footage).
- **`demo_embedding_match.py`** → *how the fix is computed*: the FM embeds the live frame, we cosine-match
  it against candidate locations tiled over the ortho map, the peak is the position fix. The match sharpens
  from a broad region prior (≈660 m @ 5.9 km) to a metric fix (≈44–57 m @ 1.2–2 km, peak-sim 0.97–0.99) —
  the visual proof of "coarse prior high up, metric fix low down," and why vision is fused progressively.
- **`demo_navigation.py`** → the ESKF correcting itself: INS estimate starts 150 m / 420 m-3σ off, each
  vision/MARCONI/radar fix snaps it to truth, uncertainty collapses to metres, lands 0.8 m from aim @ 1.2 m/s.
- **`demo_montecarlo_ellipse.py`** → the 1000-trial touchdown scatter + P50/P90/P99 circles (98.8 %).
- `render_hazard_scene.py` → rocks + cast shadows → HDA (97.7 % recall).

## 10. Note on PANGU licensing

No free, open-source, trial, or evaluation version exists. Two channels only: **ESA-funded activities**
obtain it at no direct cost via a licence-request form (approval required — ESA funded its development);
**non-ESA users purchase** it through STAR-Dundee (no public pricing; academic/research licences not
advertised — ask directly). Because PANGU is a *ground/offline* tool (it generates data and reference
renders and never runs on the vehicle), the open-weights/flight-deployment constraint that rules out a
closed *flight* model does **not** apply here — the only gate is obtaining a licence.
