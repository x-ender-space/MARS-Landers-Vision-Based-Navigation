# VELARYA — Vision-Based Navigation for Mars Landers

Terrain-relative navigation (TRN) for Mars entry, descent and landing, evaluated on **real descent imagery** from three
cameras and two missions. The Perseverance Lander Vision System camera (LCAM) and Rover Down-Look camera cover Jezero
crater, and the Curiosity Mars Descent Imager (MARDI) covers Gale crater. Every result is scored in metres against
SPICE-reconstructed trajectories.

**Paper:** [Terrain-Relative Navigation on Real Mars Descent Imagery: Geometry, Learned Representations, and Reusable
Embedding Maps](docs/paper/trn_real_descent_ieee.pdf) (IEEE format; LaTeX source in `docs/paper/`).

## Main results

| | LCAM (Jezero) | Down-Look (Jezero) | MARDI (Gale) |
|---|---|---|---|
| Terminal error with real vision (median of 5 seeds) | **6.4 m** | **4.7 m** | **4.1 m** |
| Without vision (inertial + Doppler + altimeter) | 160 m | 157 m | 111 m |

- **Single frame:** 18.9 m median error on held-out LCAM frames from a 150 m prior. The initial 2-D map registration
  gave 243–843 m.
- **Geometry first:** three error sources in the ground-truth and rendering chain were found and corrected: a 5.4 %
  map-scale error, a spacecraft-clock misreading of up to 1 s, and a nadir reference that ignored camera attitude.
- **Foundation models:** a Mars-adapted DINOv2 model is a strong region-level prior but does not help metric alignment.
  For kilometre-scale acquisition, a fine-tuned retrieval head matches FFT correlation at 128 bytes per map tile, 6–14×
  less onboard data than the image map.
- **Landing statistics:** a 1000-trial Monte Carlo gives a 9.3 m median and 37.4 m P99 landing miss, with 99.1 % of
  landings within 50 m.

## Demo videos

The three real descents replayed through the navigator. Each shows the real frame, the map rendered at the estimated
pose, the trajectory, and the error against altitude. Previews below; click one for the full-resolution video.
Details in [demo/v2/README.md](demo/v2/README.md).

**Perseverance LCAM, Jezero crater** — direct alignment

[![Perseverance LCAM descent at Jezero crater replayed through the navigator](demo/v2/navigation_real_lvs_preview.gif)](demo/v2/navigation_real_lvs.mp4)

**Perseverance Rover Down-Look Camera, Jezero crater** — SIFT + bearing solver

[![Perseverance Rover Down-Look Camera descent at Jezero crater replayed through the navigator](demo/v2/navigation_real_m2020_rdcam_preview.gif)](demo/v2/navigation_real_m2020_rdcam.mp4)

**Curiosity MARDI, Gale crater** — LoFTR + bearing solver

[![Curiosity MARDI descent at Gale crater replayed through the navigator](demo/v2/navigation_real_msl_mardi_preview.gif)](demo/v2/navigation_real_msl_mardi.mp4)

Each video is one run with one random starting error (about 150 m) and sensor noise; the paper reports the median of
five such runs.

## Repository layout

| Path | Contents |
|---|---|
| `src/velarya/runtime/` | Error-state inertial navigator with χ² gating, map-tie covariance floor and fault isolation |
| `src/velarya/geometry/`, `src/velarya/head_a/` | Camera models, camera-frame map rendering, 6-DoF direct alignment |
| `src/velarya/matching/` | Feature matchers (SIFT, LoFTR, LightGlue, RoMa, ZNCC) with bearing least-squares and PnP solvers |
| `src/velarya/bench/` | Real-descent benchmark: frames, SPICE truth, true-ENU maps, camera calibration |
| `src/velarya/fm/` | Foundation-model training and retrieval |
| `src/velarya/montecarlo/` | Powered-descent Monte Carlo |
| `scripts/v2/` | Experiment, benchmark and video scripts |
| `results/registry/` | One JSON record per run (code commit, configuration, artifact hashes) |
| `docs/paper/` | Paper source, table and figure generators |

## Reproducing

```bash
pip install -e ".[dev]"
pytest -m "not spark and not cloud"      # unit tests (CPU, synthetic data)
python docs/paper/make_tables.py         # paper tables from results/registry/
python docs/paper/make_figures.py        # paper figures from results/paper_inputs/
```

The experiments use public data only: PDS descent images, NAIF SPICE kernels, HiRISE and USGS maps (full list and links
in Appendix A of the paper). Running them needs a GPU; the benchmark entry point is `scripts/v2/run_lvs_benchmark.py`.

## Contact

Alfredo Mensi and the X-ENDER Space s.r.o. Team — a.mensi@x-ender.com
