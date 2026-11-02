# FM evaluation + new real descent data (2026-11-02)

Follow-up to [V2_PROGRAM.md](V2_PROGRAM.md). This round asked four questions:

1. Do FM features help inside the pose solver?
2. Does FM retrieval help under km-scale uncertainty?
3. Does a fine-tuned FM help?
4. Can more public real-descent data be added?

All numbers come from real frames scored against SPICE truth, with records in `results/registry/`.

## 1. FM patch tokens as pose-solver channels (`lvs/heads/pose_*fm*`)
The PCA basis was fit on the calibration fold. Scores are pooled over both held-out folds (219 trials
per row), from a 150 m prior, on M2020 LCAM frames.

| channels | median | <25 m | fix rate |
|---|---|---|---|
| **LCN only (v2 default)** | **18.9 m** | **0.62** | 0.74 |
| LCN + Mars FM (RC) | 26.8 m | 0.47 | 0.65 |
| LCN + CLAY | 31.5 m | 0.44 | 0.67 |
| LCN + fine-tuned FM adapter | 28.6 m | 0.46 | 0.51 |
| Mars FM / CLAY / fine-tuned adapter alone | 79 / 68 / 135 m | ≤0.17 | ~0.8 |

**Verdict.** Frozen FM tokens (14 px grid) are too coarse for a metric fix, and stacking them dilutes the
precise channel. Fine-tuning a dense adapter on synthetic relit renders did not transfer to real frames.

## 2. km-scale acquisition (`lvs/acquisition_v2/*`; 44 frames, 1–7 km AGL; σ = 1, 3, 8 km)
Every method gets the same rectified frame and the same prior window, and every coarse estimate goes
through the same pose-align refinement.

| method (σ = 3 km; 1 and 8 km are similar) | final median | <50 m | confident-wrong | GFLOP/query | onboard data, 1–1.8 km band |
|---|---|---|---|---|---|
| FFT correlation vs the onboard ortho | 26 m | 0.60 | 0.22 | **1.7** | 4.2 MB map |
| Mars FM retrieval, fp16 DB | 25 m | 0.65 | 0.20 | 1017 | 8.7 MB |
| CLAY retrieval, fp16 | 24 m | 0.53 | 0.25 | 1017 | 8.7 MB |
| **Fine-tuned retrieval head**, fp16 | 23 m | 0.67 | 0.18 | 1017 | 8.7 MB |
| **Fine-tuned head, int8-128 DB** | 24 m | **0.72** | **0.11** | 1017 | **0.6 MB** |
| Mars FM, int8-128 DB | 57 m | 0.43 | 0.41 | 1017 | 0.6 MB |

**Verdict.** Accuracy is a tie within noise (~88 trials per cell, ±0.05 on the rates). The FM's real
advantage is **storage**: once fine-tuned, its embeddings survive 128-byte quantisation and need about
7× less onboard data than the correlation map. That costs about 600× the compute per query with ViT-L.
The raw (non-fine-tuned) FM does not survive compression.

A bug found and fixed along the way: the first run rectified the correlation template at the wrong
scale (22 % off in one altitude band), which made "retrieval beats correlation" look true. The fixed
run is above, and a regression test now guards it.

## 3. Fine-tuning (`scripts/v2/train_fm_adapter.py`)
The backbone stays frozen. Two light heads are trained (dense adapter and GeM retrieval head) on Jezero
**orbital-only** data: re-lit descent-like renders from the DTM (new sun angle, opposition hotspot,
haze, vignetting, sensor effects) against the ortho. **No real descent frame is used in training.**

- Synthetic validation: retrieval R@1 goes from 0.44 (frozen) to 0.71.
- Real frames: no gain for dense alignment (§1). Small gain and much better compressibility for
  retrieval (§2).

## 4. New real descent data (`velarya/bench/sites.py`, `pds_io.py`)
| site / camera | frames used | truth | status |
|---|---|---|---|
| Jezero, M2020 LCAM (existing) | 73 | SPICE + CK | benchmark |
| **Jezero, M2020 Rover Down-Look Camera** (PDS `mars2020_edlcam_ops_calibrated`) | 163 (13.4 km → 50 m) | SPICE + CK, µs SCLK | **done** |
| **Gale, MSL MARDI** (PDS `MSLMRD_0001` DRCL RDR; NAIF `msl_edl_v01`) | 171 usable (9.8 km → 50 m) | SPICE + CK | **done — second site** |
| MER DIMES, Ingenuity navcam, Zhurong | — | partial or none | listed in the discovery notes, not integrated |

**Down-look camera results.** Self-calibration found FOV ≈ 35°, the image rotated 180°, and a **57 ms
camera-clock latency** (rotation residuals correlate with angular rate, r = 0.71).

| head (held-out, 326 trials) | median | 60–500 m | 0.5–1.5 km | 1.5–4 km | >4 km |
|---|---|---|---|---|---|
| **SIFT → bearing LS** | **50 m** | **6 m** | 33 m | 54 m | 135 m |
| LoFTR | 56 m | 5 m | 32 m | 53 m | 140 m |
| pose-align (LCN) | 141 m | 187 m | 45 m | 38 m | 213 m |

INS replay: **SIFT gives 4.9 m terminal, NEES 2.8**, against 137 m without vision. With pose-align the
replay reaches 185 m with NEES 287: overconfident fixes pass the gate.

**Lesson.** The best vision head depends on the camera. The narrow-FOV down-look camera favours feature
matching; the wide-FOV LCAM favours direct alignment. The head must be chosen and its noise floor fitted
per camera on that camera's calibration fold, or the gate admits confidently wrong fixes.

**Gale (MSL MARDI) — second site, mission, camera and season.**

- **Data products.** Use the DRCL products, which are geometrically linearised: DRCX keeps MARDI's lens
  distortion, and a pinhole fit then inflates the FOV.
- **Terrain.** The USGS Gale DEM (1 m) and 25 cm ortho mosaics are read over HTTP from their internal
  overviews, with block-wise retries.
- **Timing.** The MARDI image times run **2.9 s ahead of SPICE time**. This was found by maximising
  real-vs-render agreement on the calibration fold: 0.09 → 0.33. At that offset the calibrated FOV
  (78°) equals the FOV implied by the product's own CAHV model (1301.5 px focal length over 2108 px),
  which is an independent confirmation.
- **Registration.** After calibration, the render at SPICE truth registers to within 1–6 px from 8.6 km
  down to 478 m.
- **Label caveat.** The DRCL label's CAHV is expressed in ROVER_NAV_FRAME with the camera axis along −Z,
  a different sign convention from SPICE MSL_ROVER. Attitude therefore comes from SPICE `MSL_MARDI`
  (`VELARYA_MARDI_CAHV=1` switches to the label model).

| head (held-out, 342 trials) | median | 60–500 m | 0.5–1.5 km | 1.5–4 km | >4 km |
|---|---|---|---|---|---|
| **LoFTR → bearing LS** | **30.9 m** | **4 m** | **6 m** | 20 m | 71 m |
| pose-align (LCN) | 39.7 m | 180 m | 12 m | 14 m | 48 m |
| pose-align (gradient) | 40.8 m | 183 m | 10 m | 20 m | 52 m |
| SIFT | silent on every frame (too few consistent matches on the washed-out MARDI images) | | | | |

INS replay: **LoFTR gives 4.1 m terminal** (154/171 frames accepted; NEES 0.2, so the 10 m map-tie floor
is conservative here), against **58 m without vision**.

**Cross-site summary (INS replay, real frames).** No head was tuned on the test frames; only the camera,
time offset and noise floor were fitted on the calibration fold.

| site · camera | best head | terminal error | no vision |
|---|---|---|---|
| Jezero · LCAM (87°) | pose-align | 6.6 m | 150 m |
| Jezero · Rover Down-Look (35°) | SIFT | 4.9 m | 137 m |
| Gale · MARDI (78°) | LoFTR | 4.1 m | 58 m |

## 5. Is it worth training a new FM?
**Not as the navigation backbone. Possibly as a small, targeted retrieval model, if the mission needs
it.** The evidence, all from real frames:

1. **Metric fix (the job that sets landing accuracy).** FM features, frozen or fine-tuned, made the pose
   solver worse. On all three real cameras, a hand-made-feature aligner or an off-the-shelf matcher
   (SIFT/LoFTR) does the job at 4–7 m in the INS replay. A new or bigger FM backbone attacks a
   bottleneck that the data show is not the bottleneck. Patch-14 tokens are structurally too coarse,
   and v1's patch-8 attempt didn't change the system result.
2. **km-scale acquisition.** FM retrieval ties FFT correlation on accuracy. Its real advantage is a
   ~7× smaller onboard database (0.6 MB vs 4.2 MB per band), and only the **fine-tuned** head keeps its
   accuracy at 128-byte quantisation. That is worth having only if the mission is storage-bound or needs
   lost-in-space re-acquisition over areas too large for an image map.
3. **Compute.** ViT-L costs ~1 TFLOP per query against ~2 GFLOP for correlation. Any flight FM must be
   distilled to the ~1–5 GFLOP class before the storage benefit is worth the compute.

**If you do train one, train for that job, on real cross-sensor data:**
- **Task.** A small retrieval encoder (ResNet-18/ViT-S class, distilled from RC) with a GeM head, a
  multi-scale tile database and hard negatives from neighbouring tiles. Product-quantise it for
  onboard storage.
- **Data.** The three real descent cameras now in the benchmark (407 frames with truth at two sites)
  give **real** query↔ortho positives. Add HiRISE/CTX repeat imaging at different sun and season as
  real illumination pairs. The synthetic relighting used here did not transfer to the dense task.
- **Protocol.** Train on one site and test on the other (Jezero↔Gale), with the km-scale acquisition
  benchmark plus INS replay as the gate.

**Higher-value levers than a new FM.**
- **Per-camera head selection and calibration.** The wrong head turned 4.9 m into 185 m on the same
  frames.
- **Fine-tune LoFTR on real descent↔ortho pairs.** It is already 4–6 m below 1.5 km zero-shot.
- **A map-bias state in the INS.**
- **CTX coverage for the >4 km band**, the weakest band at every site.
