# Navigation demos with real descent images

Companion videos to the paper *Terrain-Relative Navigation on Real Mars Descent Imagery* (`docs/paper/`).
Each video replays a real descent through the navigator. Every vision fix comes from a **real descent image**:

1. the camera's vision head turns the frame into a horizontal position fix,
2. the χ² gate accepts or rejects it,
3. accepted fixes are fused into the error-state inertial navigator.

The truth is the SPICE-reconstructed trajectory.

| video | site · camera | vision head | real frames (accepted) | final error | no vision |
|---|---|---|---|---|---|
| `navigation_real_lvs.mp4` | Jezero · Perseverance LCAM | direct alignment (gradient) | 73 (59) | **6.2 m** | 85.7 m |
| `navigation_real_m2020_rdcam.mp4` | Jezero · Perseverance Rover Down-Look camera | SIFT + bearing solver | 163 (134) | **3.9 m** | 73.7 m |
| `navigation_real_msl_mardi.mp4` | Gale · Curiosity MARDI | LoFTR + bearing solver | 171 (154) | **4.4 m** | 58.3 m |

Each video is one run with one random starting error (about 150 m) and sensor noise. The paper reports the median of
five such runs (Table "Replay of the real descents"). The no-vision error depends strongly on that random draw (about
25–510 m across the five runs).

## Panels
- **Real frame.** The real descent frame, labelled ACCEPTED or REJECTED.
- **Map render.** The map rendered at the navigator's current estimate. When the two images match, the estimate is right.
- **Map.** SPICE truth (green), the navigator's estimate (red), accepted fixes (○) and rejected fixes (×).
- **Zoom.** Around the vehicle, with the 3σ ellipse and recent fixes.
- **Error vs altitude.** Horizontal error with real vision and with inertial, Doppler and altimeter aiding only.
- **Claimed 3σ vs actual error.** Vertical lines mark vision frames (blue accepted, orange rejected).

## What is real and what is modelled
- **Real:** the descent images; the SPICE trajectory and attitude; the HiRISE (Jezero) and USGS (Gale) maps.
- **Modelled:** IMU, Doppler velocity and altimeter, derived from the SPICE truth plus noise.
- **Calibration:** camera models, time offsets and noise floors were fitted on a calibration fold.
- **Display only:** the MARDI frames are shown with local contrast enhancement; the navigation uses its own normalisation.

## What to look for
- **The 3σ floor.** The claimed 3σ does not drop below 30 m. That is the deliberate 10 m map-tie floor, so the filter
  is conservative at the end of the descent.
- **High altitude.** Above about 6 km the fixes are weak: the high-resolution map runs out and ground pixels are coarse.
  With the Down-Look camera at Jezero the error briefly exceeds the no-vision run before it converges.
- **Near the ground.** Frames below the vision window (60 m for LCAM, 50 m for the other cameras) show
  "REJECTED (out_of_window)" by design.

Reproduce (requires the datasets and a GPU): `python scripts/v2/demo_navigation_real.py --site {lvs|m2020_rdcam|msl_mardi}`
(add `--still 0.6` for the single still used as the paper's demo figure).
