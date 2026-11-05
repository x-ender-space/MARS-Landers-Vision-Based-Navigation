# Mars Foundation Model v3 — dense, metric, real-supervised (plan)

## 0. Why a new model, and what it must do

Evidence from real descent imagery (three cameras, two sites; SPICE truth):

| finding | consequence for v3 |
|---|---|
| A global FM embedding is a **region** prior. Within a 50 km prior the metric error is ≈ chance. | Metric position must come from **dense** features plus geometry. |
| Frozen FM tokens (14 px grid) as alignment channels make the pose solver **worse** (18.9 → 26.8 m). | We need **sharper** features at about 4 px stride, not 14 px. |
| A head fine-tuned on **synthetic** relit renders did not transfer to real frames. | Supervision must come from **real** descent↔orbital correspondences. |
| Off-the-shelf dense matchers transfer zero-shot: LoFTR 4–6 m below 1.5 km at Gale; RoMa (DINOv2 + matcher) 30 m median at Jezero. | The **architecture class** is right (backbone + dense matcher). It lacks Mars and descent supervision. |
| At km scale, FM retrieval ties correlation, and only a **fine-tuned** head survives 128-byte compression. | A **retrieval head** trained for compression is the second output. |

v3 is therefore a **two-output model**:
- **(a)** a dense matcher producing sub-pixel correspondences between a descent frame and a map render, which feeds the bearing least-squares solver and the INS;
- **(b)** a compressible global descriptor for km-scale acquisition and mission-to-mission maps.

Both are trained on **real** pairs and evaluated by **site hold-out**.

## 1. Architecture

Input: image $I\in\mathbb{R}^{H\times W}$ (descent frame or map render), resized to $448\times448$.

1. **Backbone (initialised, not scratch).** ViT-L/14 with registers, initialised from the Mars RC model
   (DINOv2 ViT-L/14 teacher weights from the CLAY v1.5 checkpoint → DINOv2 + KoLeo + descent augmentation, adapted on 1.8 M CTX tiles). It outputs patch tokens
   $T\in\mathbb{R}^{32\times32\times1024}$. Phase 1 keeps it frozen; phase 2 unfreezes the last $k$
   blocks (or LoRA rank 16).
2. **Coarse descriptors.** $F_c = \mathrm{norm}(W_c T)\in\mathbb{R}^{32\times32\times d_c}$, with
   $d_c=256$.
3. **Fine branch.** A CNN stem on the raw image ($3\times$ conv stride 2) gives
   $S\in\mathbb{R}^{112\times112\times64}$. It is fused with the upsampled tokens:
   $F_f=\mathrm{norm}\big(\phi([\,S\,;\,\mathrm{up}_{3.5}(W_u T)\,])\big)\in\mathbb{R}^{112\times112\times d_f}$,
   with $d_f=128$ and stride 4 px.
4. **Retrieval head.** Signed GeM pooling $g=\big(\tfrac1N\sum_i|T_i|^p\big)^{1/p}\odot\mathrm{sign}(\bar T)$,
   then an MLP to $\mathbb{R}^{256}$, then $\ell_2$ normalisation. It is stored compressed with
   PCA-128 and int8, i.e. 128 B per tile.

## 2. Matching (inference)

Coarse similarity between live ($\ell$) and reference ($r$) tokens is
$S_{ij}=\langle F_c^\ell(i),F_c^r(j)\rangle/\tau$. The dual-softmax probability is
$$P_{ij}=\mathrm{softmax}_i(S_{\cdot j})\,\mathrm{softmax}_j(S_{i\cdot}).$$
Coarse matches are mutual nearest neighbours with $P_{ij}>\theta_c$.

Fine refinement: for each coarse match $(i,j)$, take a $w\times w$ window $\Omega_j$ around $j$ on the
stride-4 grid of $F_f^r$. The sub-pixel location is the soft-argmax
$$\hat u_j=\sum_{k\in\Omega_j}\mathrm{softmax}_k\!\big(\langle F_f^\ell(i),F_f^r(k)\rangle/\tau_f\big)\,u_k,$$
with variance $\sigma^2_j=\sum_k p_k\lVert u_k-\hat u_j\rVert^2$ used as a per-match weight.

Each matched reference pixel carries its 3-D map point $X_j$ (from the renderer). Live bearings then
give the camera centre by the known-attitude bearing least squares of the v2 solver, with covariance
$\big(\sum_i (I-b_ib_i^\top)/(\sigma_i^2\rho_i^2)\big)^{-1}$, which feeds the χ² gate and the INS.

## 3. Supervision from real descents (no hand labels)

For a real frame with calibrated true pose $(R^\star,C^\star)$:
1. **Pose refinement.** Run rotation-plus-translation direct alignment at the SPICE pose with a tight
   prior ($\sigma_C=2$ m, $\sigma_R=1°$). This yields $(\tilde R,\tilde C)$ and absorbs residual
   attitude and calibration error. Frames whose refined ZNCC $<\zeta_{\min}$ are dropped.
2. **Perturbed reference.** Render the map at $(R',C')=(\tilde R\exp(\delta\theta^\wedge),\tilde C+\delta C)$,
   with $\delta C\sim\mathcal N(0,(0.1\,\ell)^2I)$ where $\ell$ is the footprint and
   $\delta\theta\sim\mathcal N(0,(1°)^2I)$. The renderer returns $X(u)$ for every reference pixel $u$.
3. **Ground-truth flow.** Project into the live view: $u^\ell=\pi\big(\tilde R^\top(X(u)-\tilde C)\big)$.
   Keep valid, in-image, non-occluded pixels. That gives about $10^4$ correspondences per pair, from
   real imagery, with no annotation.

Label noise is bounded by the registration floor measured in the benchmark (1–6 px at 512 px), which
is below the coarse cell (14 px). The fine loss is weighted down where the refined ZNCC is low.

## 4. Losses

- **Coarse.** Negative log-likelihood of the dual-softmax at ground-truth coarse pairs $\mathcal M_c$:
  $\mathcal L_c=-\frac1{|\mathcal M_c|}\sum_{(i,j)\in\mathcal M_c}\log P_{ij}$.
- **Fine.** For each ground-truth pair at stride 4, InfoNCE over the window:
  $\mathcal L_f=-\log\frac{\exp(\langle f^\ell_i,f^r_{j^\star}\rangle/\tau_f)}{\sum_{k\in\Omega}\exp(\langle f^\ell_i,f^r_k\rangle/\tau_f)}$,
  plus a sub-pixel regression term $\lVert\hat u_j-u^\star_j\rVert^2/\sigma_j^2+\log\sigma_j^2$
  (heteroscedastic, so $\sigma_j$ is calibrated).
- **Retrieval.** Symmetric InfoNCE between the live global descriptor and the map-tile descriptor at the
  same location, with spatially adjacent tiles as hard negatives:
  $\mathcal L_g=\tfrac12\big[\mathrm{CE}(QK^\top/\tau_g,I)+\mathrm{CE}(KQ^\top/\tau_g,I)\big]$.
- **Compression-aware.** Each step also scores $\hat q=\mathrm{dequant}(\mathrm{quant}(\mathrm{PCA}_{128}(q)))$
  through the same InfoNCE (straight-through), so that the 128-byte code is what is trained.
- **Total.** $\mathcal L=\mathcal L_c+\lambda_f\mathcal L_f+\lambda_g\mathcal L_g$.

## 5. Data and splits

| source | frames | site | use |
|---|---|---|---|
| M2020 LCAM | 73 | Jezero | real pairs |
| M2020 Rover Down-Look Camera | 437 (3 fps, 13.4 km → 50 m) | Jezero | real pairs |
| MSL MARDI (DRCL) | 612 (9.8 km → touchdown) | Gale | real pairs |
| HiRISE/CTX repeat imaging | — | many | real illumination pairs (phase 3) |
| synthetic relit renders | unlimited | any DTM | warm-up only |

**Protocol: train on one site, test on the other** (Jezero → Gale and Gale → Jezero). Within a site,
temporally adjacent frames are near-duplicates, so a frame-level split would leak.

## 6. Evaluation gates (all on the held-out site, real frames, SPICE truth)

1. Single-frame fix: median error, fraction within 25 m, confident-wrong rate, NEES, against SIFT,
   LoFTR, RoMa and pose-align on the same frames.
2. INS replay: terminal error and NEES.
3. km-scale acquisition: success within 50 m against correlation; storage and compute per query.
4. Compute: GFLOP per fix; the flight target is about 5 GFLOP after distillation.

A v3 component is adopted only if it beats the best existing head on the held-out site.

## 7. Phases

| phase | content |
|---|---|
| P1 | real-pair generator, frozen-backbone dense head (coarse + fine), cross-site evaluation |
| P2 | unfreeze the last blocks / LoRA; synthetic warm-up; retrieval head with compression-aware loss |
| P3 | HiRISE/CTX repeat-imaging pairs; Ingenuity revisits; a Mars-scale embedding atlas |
| P4 | distillation to a flight-size student (ResNet-18 / ViT-S), INT8, and latency on target hardware |

## 8. Risks

- **Small real dataset.** About 1.1 k frames, but about $10^7$ correspondences. *Mitigation:* a frozen
  backbone, light heads, heavy geometric augmentation and site hold-out.
- **Label noise from truth error.** *Mitigation:* pose refinement, ZNCC filtering and
  heteroscedastic weighting.
- **Overfitting to two sites.** *Mitigation:* phase 3 adds orbital repeat pairs from many sites.

## 9. Phase-1 results (2026-11-03) and the revised phase 2

Real pairs built: LCAM 228, Down-Look 1 084 (3 fps), MARDI 1 440 (all 612 frames), each with about $10^3$ GT
correspondences. Registry records are under `fm3/*`.

| model | trained on | tested on | fix | median | INS terminal | NEES |
|---|---|---|---|---|---|---|
| v3 phase 1 (frozen RC + 1.1 M-param heads) | Jezero | Gale | 1 % | 137 m | 67.8 m | 48 |
| v3 phase 1 | Gale | Jezero LCAM | 83 % | 35 m | **4.6 m** | **1.2** |
| LoFTR, coarse transformer fine-tuned | Jezero | Gale | 0 % | — | 55 m (no fixes) | — |

Reference points: best LCAM head 6.6 m (direct alignment); zero-shot LoFTR on MARDI 4.1 m.

**Findings**
- **Real cross-mission supervision transfers.** The model trained on Gale navigates the Jezero descent to 4.6 m
  with honest covariance.
- **The from-scratch head is too weak in the other direction.** Of its matches on Gale, 10–22 % are correct,
  against 72 % for zero-shot LoFTR. Clean Jezero imagery does not teach MARDI's haze.
- **Naive LoFTR fine-tuning failed.** Full coarse fine-tuning with a plain NLL loss flattened confidences below the
  internal threshold, so it returned no matches.

**Revised phase 2**
1. Initialise the matching head from a pretrained dense matcher (LoFTR / RoMa), not from scratch.
2. Use the matcher's own focal loss at LR ≤ 1e-6, with partial unfreezing or LoRA, and select checkpoints by
   held-out metres rather than validation loss.
3. Train on the union of sites (leave-one-site-out), with photometric and haze augmentation drawn from MARDI
   statistics, and add orbital repeat-imaging pairs.
4. Keep the phase-1 Gale model as the cross-mission baseline (4.6 m on Jezero).
