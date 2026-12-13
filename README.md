# VELARYA — Vision-Based Navigation for Mars Landers

Code, results and paper for terrain-relative navigation (TRN) during Mars descent, evaluated on **real descent
images** against reconstructed flight trajectories.

**Paper:** [Terrain-Relative Navigation on Real Mars Descent Imagery: Geometry, Learned Representations, and Reusable
Embedding Maps](docs/paper/trn_real_descent_ieee.pdf) (LaTeX source in `docs/paper/`).

## Scope

| | |
|---|---|
| **Problem** | Estimate the lander's horizontal position during descent by matching camera frames to an orbital map |
| **Data** | Perseverance LCAM and Rover Down-Look Camera (Jezero), Curiosity MARDI (Gale); NAIF SPICE trajectories as truth; HiRISE and USGS maps |
| **Method** | Calibrated camera model, map rendered in the camera frame, per-camera vision head, χ² gate, error-state inertial navigator |
| **Evaluation** | Offline replay of the recorded descents; error in metres against SPICE truth; calibration and test frames kept separate |
| **Not included** | Flight software, real-time or hardware tests, the raw datasets (public, see [Data](#data)) |
| **Inertial sensors** | IMU, Doppler velocity and altimeter are modelled from the SPICE trajectory plus noise |

## Pipeline

```mermaid
flowchart LR
  subgraph G["Ground (once per site)"]
    M["Orbital map + DTM"] --> E["Resample to local ENU grid"]
    C["Calibration frames"] --> K["Camera model:<br/>orientation, focal length,<br/>mounting, time offset"]
    C --> N["Measurement noise floor"]
    E -.-> T["Tile embeddings<br/>(128 B, optional)"]
  end
  subgraph O["Onboard (per frame)"]
    F["Descent frame"] --> H["Vision head<br/>(direct alignment or<br/>features + bearing solver)"]
    R["Map rendered at<br/>the prior pose"] --> H
    H --> X["χ² gate"] --> I["Error-state INS<br/>(IMU, Doppler, altimeter)"]
    I -- "prior" --> R
    A["Acquisition<br/>(only when the prior is wide)"] -.-> R
  end
  E --> R
  K --> H
  N --> X
  T -.-> A
```

## Results

Terminal horizontal error after replaying each real descent (median of five runs, 150 m initial error):

| Camera, site | Vision head | With vision | Without vision |
|---|---|---|---|
| Perseverance LCAM, Jezero | Direct alignment | 6.4 m | 160 m |
| Perseverance Down-Look, Jezero | SIFT + bearing solver | 4.7 m | 157 m |
| Curiosity MARDI, Gale | LoFTR + bearing solver | 4.1 m | 111 m |

- Single-frame median error on held-out LCAM frames: 18.9 m from a 150 m prior. The truth reference itself is
  accurate to about 10 m.
- 1000-run powered-descent Monte Carlo using real-frame errors: 9.3 m median and 37.4 m P99 landing miss.
- Foundation-model features (DINOv2 adapted to Mars) do not improve metre-level alignment. For kilometre-scale
  acquisition, a retrieval head matches FFT correlation with 128 bytes per map tile.
- Limitations are discussed in Section XII-C of the paper.

## Demo videos

Each video replays one descent: real frame, map rendered at the estimate, trajectory, error against altitude, and
claimed 3σ against actual error. Click a preview for the full video; details in [demo/v2/README.md](demo/v2/README.md).

**Perseverance LCAM, Jezero crater**

[![Perseverance LCAM descent at Jezero crater](demo/v2/navigation_real_lvs_preview.gif)](demo/v2/navigation_real_lvs.mp4)

**Perseverance Rover Down-Look Camera, Jezero crater**

[![Perseverance Rover Down-Look Camera descent at Jezero crater](demo/v2/navigation_real_m2020_rdcam_preview.gif)](demo/v2/navigation_real_m2020_rdcam.mp4)

**Curiosity MARDI, Gale crater**

[![Curiosity MARDI descent at Gale crater](demo/v2/navigation_real_msl_mardi_preview.gif)](demo/v2/navigation_real_msl_mardi.mp4)

Each video is one run with one random starting error (about 150 m) and sensor noise; the paper reports the median of
five such runs.

## Repository layout

| Path | Contents |
|---|---|
| `src/velarya/bench/` | Real-descent benchmark: frame loading, SPICE truth, ENU maps, camera calibration |
| `src/velarya/geometry/` | Camera models, ray–DTM intersection, camera-frame map rendering |
| `src/velarya/head_a/` | Direct (6-DoF) image alignment with Hessian covariance |
| `src/velarya/matching/` | SIFT, LoFTR, LightGlue, RoMa and ZNCC matchers; bearing least-squares and PnP solvers |
| `src/velarya/runtime/` | Navigator: error-state INS, χ² gate, map-tie covariance floor, fault isolation |
| `src/velarya/montecarlo/` | Powered-descent Monte Carlo |
| `src/velarya/fm/`, `src/velarya/fm3/` | Foundation-model training, retrieval head, dense matcher |
| `scripts/v2/` | Benchmarks (`run_lvs_benchmark.py`, `run_site_benchmark.py`), experiments (`exp_*.py`), training (`train_*.py`), diagnostics (`diag_*.py`), videos (`demo_navigation_real.py`) |
| `results/registry/` | One JSON record per run: code commit, configuration, artifact hashes, metrics |
| `results/paper_inputs/` | Run outputs used by the figure script |
| `docs/paper/` | Paper source and PDF, table and figure generators |
| `tests/unit/` | Unit tests (CPU, synthetic data) |

## Usage

```bash
pip install -e ".[dev]"
pytest -m "not spark and not cloud"      # unit tests
python docs/paper/make_tables.py         # paper tables from results/registry/
python docs/paper/make_figures.py        # paper figures from results/paper_inputs/ (needs matplotlib)
```

Benchmarks and training need the datasets below and a GPU; entry points are in `scripts/v2/`. GPU environments are
described in `envs/` and selected through the profiles in `conf/profile/`.

## Data

All data are public and are not included in the repository: PDS descent images (Mars 2020 EDL cameras, MSL MARDI),
NAIF SPICE kernels, HiRISE and USGS orthomosaics and DTMs. Sources and links are listed in Appendix A of the paper.

## Citation

```bibtex
@misc{mensi2026trn,
  title  = {Terrain-Relative Navigation on Real Mars Descent Imagery: Geometry, Learned Representations,
            and Reusable Embedding Maps},
  author = {Mensi, Alfredo and {X-ENDER Space s.r.o. Team}},
  year   = {2026},
  url    = {https://github.com/x-ender-space/MARS-Landers-Vision-Based-Navigation}
}
```

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Contact: Alfredo Mensi, X-ENDER Space s.r.o. — a.mensi@x-ender.com
