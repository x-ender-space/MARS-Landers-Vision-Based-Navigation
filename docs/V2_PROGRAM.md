# VELARYA TRN v2 — real-frame program (2026-11-02)

v2 re-targets the program at the bottleneck the v1 evidence pointed to: **metric navigation on real
descent imagery**. v1 (`../velarya`, kept untouched) had 0.16–1 m accuracy in simulation, but every one
of those numbers rendered the "camera" frame and the reference from the same source. Its only real
metric results were 168–2350 m (DGX `validate_m2020_*.txt`, 2026-10-25).

All numbers below are **real Perseverance LVS frames scored in metres against SPICE truth**, unless
marked otherwise. Every number has a record in `results/registry/`; per-frame rows are in `results/lvs_v2/`.

## 1. Headline

| | v1 method | **v2** | no vision |
|---|---|---|---|
| Single-frame fix, held-out frames, 150 m prior (median) | 243 m (with CLAY) / 844 m | **19–20 m** (11 m at 0.5–1.5 km AGL) | — |
| INS replay of the real descent, terminal (<2 km) median | 235 m | **6.6 m** (σ 10 m, NEES 1.6) | 150 m |
| Monte-Carlo landing, real-frame vision model with map-tie errors | P50 13 m, P99 108 m, 93.4 % | **P50 9.3 m, P99 37 m, 99.1 %**, NEES 2.1 | — |

v1 vision did *worse than flying without vision* on the real descent (235 m vs 150 m). v2 vision cuts the
no-vision error by about 20×, and its claimed covariance is consistent with the actual error.

## 2. Three v1 geometry bugs found and fixed (`velarya/bench/m2020.py`)

1. **Map scale (+5.4 % east–west).** The Jezero DTM and ortho are Equirectangular with standard parallel
   0, so map x = R·λ. v1 added SPICE ENU metres straight onto map x, which stretches east–west by
   1/cos 18.4°. v2 resamples the map onto a true local-ENU grid, using exact sphere geometry and
   including curvature sag.
2. **Frame timestamps (up to 1 s off).** The LVS filename fraction is decimal seconds
   (`…_0666952777_400…` = .400 s), but SPICE's SCLK fine field counts 1/65536 ticks. v1 passed `"sec.400"`,
   which SPICE reads as 0.006 s. Confirmed by cadence: the correct reading gives a steady 3.4 s
   (3.4, 3.3, 3.4 …), while v1's gives 3, 3, 4, 3, 3, 4. The detection metric must be the *mean* interval
   change; the median picks the wrong answer (`lvs/timing_ab`).
3. **Camera frame.** v1 compared the oblique, rolled real frame against a north-up nadir crop using a
   2-D shift. v2 renders the reference in the camera's own frame, using the descent CK attitude and a
   self-calibrated camera.

**Check:** after these fixes, the v2 render at SPICE truth registers to the real frame within about
1 px from 6.4 km down to 714 m AGL (`scripts/v2/diag_real_frames.py`).

## 3. What was built (plan → module)

| Plan | Module | Notes |
|---|---|---|
| P0 | git repo; DGX scripts merged; `velarya.registry` | one JSON per run: git sha, config, artifact hashes, host |
| P0 | `velarya.runtime.TRNNavigator` | error-state INS + χ² gates + FDIR isolation + pluggable vision heads; `map_tie_sigma_m` floor |
| P0 | `HeadA(feature_fn=…)` | validated coarse→fine v2 path now in the facade |
| P1 | `velarya.bench` | M2020 loader (above), 2-fold CV camera calibration (FOV, image orientation, mount), fitted noise floors, single-frame and INS-sequence protocols |
| P2 | `velarya.geometry`, `head_a/pose_align.py` | ray-cast camera-frame rendering; 6-DoF direct alignment with attitude prior, multi-hypothesis seeds, ambiguity rejection, Hessian covariance |
| P3 | `velarya.matching` | ZNCC / SIFT / LoFTR / LightGlue / RoMa adapters; bearing-LS (known attitude) and PnP solvers |
| P4 | `velarya.montecarlo` | v1 campaign ported onto the runtime; Gaussian (v1) vs empirical real-frame vision model; per-trial map-tie bias |
| P5 | `CandidateSearch(embed_fn=…)`, `flight/compute_budget.py` | FM ablation; analytic FLOPs per fix |

**Camera self-calibration** (on the calibration fold only) gives the same answer on both folds: FOV
87° / 85°, PNG orientation rot90 = 3, mount ≈ 1.4° pitch. No public LCAM model exists (SPICE has no
LCAM IK), so this replaces v1's fixed footprint constant.

## 4. Results by plan item

### P1/P2/P3 — single-frame fixes, held-out frames (`lvs/heads/*`, 2 folds × 3 seeds = 219 trials per head)

| head | fix rate | median | p90 | <25 m | confident-wrong | NEES med (ideal ≈1.4) |
|---|---|---|---|---|---|---|
| v3 pose-align (LCN) | 0.74 | **18.9 m** | 134 m | 0.62 | 0.16 | 0.6 |
| v3 pose-align (gradient) | 0.77 | 20.3 m | 102 m | 0.59 | 0.11 | 1.7 |
| SIFT → bearing LS | 0.85 | 26.4 m | 100 m | 0.48 | 0.15 | 1.0 |
| LightGlue | 0.91 | 27.3 m | 155 m | 0.47 | 0.10 | 1.1 |
| LoFTR | 0.91 | 28.2 m | 142 m | 0.45 | 0.09 | 1.0 |
| RoMa | 0.92 | 30.5 m | 237 m | 0.44 | 0.11 | 1.8 |
| ZNCC corners | 0.76 | 35.9 m | 201 m | 0.35 | 0.22 | 1.5 |
| v1 nadir + CLAY lock | 0.89 | 243 m | 664 m | 0.01 | 0.03 | — |
| v1 nadir (as shipped) | 0.70 | 844 m | 2400 m | 0.00 | 0.00 | — |

Pose-align (gradient) by altitude: 60–500 m 14 m · 500–1500 m **11 m** · 1500–4000 m 19.5 m ·
4–15 km 53 m (fix rate 44 %).

**P3 verdict.** Zero-shot learned matchers fire more often but are less accurate than direct pose
alignment. A learned matcher is worth training only with render↔real supervision, and this benchmark
is now the gate for it.

### Sequence replay — INS + real frames (`lvs/sequence/*`, 5 seeds)
IMU synthesised from SPICE truth (bias + noise); TDS Doppler velocity and altimeter modelled, as in v1;
150 m initial error.

| vision | terminal median | final | claimed σ | NEES | accepted |
|---|---|---|---|---|---|
| **v3 pose-align** | **6.6 m** | 6.4 m | 10.0 m | 1.6 | 58/73 |
| v1 nadir | 235 m | 264 m | 122 m | 3.3 | 48/73 |
| none | 150 m | 154 m | 182 m | 0.7 | — |

Without the **map-tie floor** the same run gave 23.8 m with σ 1.8 m. The fixes share a common
map/registration error, so fusing them as independent collapsed P, after which the gate locked out
later good fixes. Honest covariance improved accuracy as well as consistency.

### P4 — Monte-Carlo landing (`mc/*`, 1000 trials, v1 dynamics/guidance/dispersions)

| vision model | success (≤50 m, soft) | miss P50 | miss P99 | NEES |
|---|---|---|---|---|
| v1 assumption (Gaussian σ≈2 m) | 99.0 % | 0.9 m | 21.6 m | 2.4 |
| real v3 rows, independent errors | 99.3 % | 2.4 m | 21.6 m | 2.5 |
| **real v3 rows + map-tie bias** | **99.1 %** | **9.3 m** | **37.4 m** | **2.1** |
| real v1 rows | 93.4 % | 13.3 m | 107.6 m | 1.9 |

The honest landing ellipse is about 10× wider than v1 claimed but still well inside a 50 m requirement.
Caveat: the campaign keeps v1's ESA MARCONI ranging (future infrastructure); `Dispersions.use_marconi=False`
removes it.

### P5 — does the FM earn its place? (`lvs/fm_ablation/*`, 600 m prior, all frames)

| coarse stage | median | <50 m | confident-wrong |
|---|---|---|---|
| none | 51.0 m | 0.49 | 0.43 |
| appearance search (no learned model) | **34.2 m** | 0.54 | 0.38 |
| Mars-FM RC embedding search | 51.3 m | 0.48 | 0.43 |

| per-fix compute (`flight/compute_budget.py`) | GFLOP |
|---|---|
| v3 pose-align | 0.11 |
| v3 + appearance search | 0.37 |
| FM ViT-L/14 embedding, 1 frame | 1017 |
| FM coarse search, 49 candidates | 50 855 |
| distilled ViT-S/14 | 94 |

**Verdict.** On real frames the FM adds no accuracy over a model-free search, at roughly 10⁴× the
compute (≈10⁴ s per frame on a RAD750-class CPU). Recommendation: take the FM out of the flight
navigation path, and keep it as a ground tool (map preparation, region retrieval, analysis).

**Limitation found.** With a 600 m prior below 1.5 km AGL, every coarse stage fails (the prior is about
the size of the footprint). The nominal descent never reaches that state, because earlier fixes keep the
INS tight (see the sequence replay). An off-nominal re-acquisition mode would need a multi-scale search.

## 5. Benchmark resolution and caveats (read before quoting numbers)

- **Ground-truth floor ≈ 10 m.** Started at the SPICE-true pose, pose-align still lands a median 12 m
  away. A constant time offset does not explain it (best dt +0.1 s → 11.8 m). The floor combines SPICE
  EDL-reconstruction accuracy, the descent-stage↔camera lever arm, DTM/ortho registration, and residual
  camera model. Sub-10 m differences between methods are below this benchmark's resolution.
- **One site, one descent:** 73 usable frames, Jezero only. MSL MARDI (Gale) is the obvious second site
  but needs ICER decompression.
- **High altitude (>4 km)** is coverage-limited: the 25 cm HiRISE mosaic is about 20 km wide. A CTX
  layer would extend it.
- **Tuning used the calibration fold only:** features (LCN σ 16 px), noise floors, camera. Scores are
  pooled over both held-out folds. The map-tie σ (10 m) comes from the calibration-fold start-at-truth
  floor.
- **The sequence and Monte-Carlo IMU/TDS/altimeter are modelled from truth**, as in v1. Only the vision
  is real.

## 6. Recommended next steps

1. **Second real site** (MARDI/Gale) to remove the single-descent caveat. Then freeze the benchmark as the
   adoption gate in CI on the DGX.
2. **Train a render↔real matcher** (LoFTR/RoMa fine-tune) with this benchmark's renders and SPICE poses
   as supervision. Zero-shot it trails pose-align by about 8 m; fine-tuned, it may combine the matchers'
   higher fix rate with pose-align's accuracy.
3. **Map-bias state in the INS** (replacing the σ floor), plus CTX coverage above 4 km.
4. **Remove the FM from the flight path**, and redirect FM effort to ground-side map products.
5. **Flight-compute HIL** for pose-align (0.1 GFLOP per fix fits rad-tolerant multicore budgets).

## 7. Reproduce

```bash
# DGX (data on the OWC); v2 env reuses the v1 venv read-only, v2 deps in /mnt/mars-trn/v2/deps
source /mnt/mars-trn/code/velarya_v2/marstrn_v2.env
python scripts/v2/run_lvs_benchmark.py            # timing, heads, sequence, fm, mc
python scripts/v2/run_lvs_benchmark.py --stage heads --merge --heads match_roma   # add/re-run heads
# laptop
pytest -m "not spark and not cloud"               # 244 passed, 1 skipped
```
