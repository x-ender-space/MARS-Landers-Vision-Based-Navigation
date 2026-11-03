# v2 navigation demos — real descent images

These are the v2 counterparts of v1's `navigation_demo.mp4`. The v1 videos in `../` and in `../../../velarya/demo/` are untouched.

In v1, every "vision fix" was the true position plus 2 m of noise, with ESA MARCONI ranging added. Here, every fix comes from a **real descent image**:

1. the v2 vision head processes the frame,
2. the χ² gate accepts or rejects the result,
3. accepted fixes are fused into the error-state INS.

The truth is the SPICE-reconstructed trajectory.

| video | site · camera | vision head | real frames (accepted) | final error | no vision |
|---|---|---|---|---|---|
| `navigation_real_lvs.mp4` | Jezero · Perseverance LCAM | pose-align | 73 (61) | **6.8 m** | 85.7 m |
| `navigation_real_m2020_rdcam.mp4` | Jezero · Perseverance Rover Down-Look Camera | SIFT | 163 (134) | **3.9 m** | 73.7 m |
| `navigation_real_msl_mardi.mp4` | Gale · Curiosity MARDI | LoFTR | 171 (154) | **4.4 m** | 58.3 m |

These are single runs (seed 0, 150 m initial prior). Multi-seed medians are in `docs/V2_PROGRAM.md` and `docs/V2_FM_AND_DATA.md`.

## Panels
- **Real frame.** The real descent frame, labelled ACCEPTED or REJECTED.
- **Map render.** The map rendered at the navigator's current estimate. When the two images match, the estimate is right.
- **Wide map.** SPICE truth (green), the navigator's estimate (red), accepted fixes (o) and rejected fixes (x).
- **Zoom.** Around the vehicle, with the 3σ ellipse and recent fixes.
- **Error vs altitude.** Horizontal error, with and without vision.
- **Uncertainty vs time.** Claimed 3σ against the actual error.

## What is real and what is modelled
- **Real:** the descent images; the SPICE trajectory and attitude; the HiRISE (Jezero) and USGS (Gale) maps.
- **Modelled:** IMU, Doppler velocity and altimeter, derived from the SPICE truth plus noise, as in v1.
- **Calibration:** camera calibration, time offsets and noise floors were fitted on a calibration fold.
- **Display only:** the MARDI frames are shown with local contrast enhancement; the navigation uses its own normalisation.

## What to look for
- **The 3σ floor.** The claimed 3σ never drops below 30 m. That is the deliberate 10 m map-tie floor, so the filter is conservative at the end of the descent.
- **High altitude.** Above about 6 km the fixes are weak: the map runs out and the ground pixels are coarse. At Jezero, with the down-look camera, the error briefly exceeds the no-vision run before it converges.
- **Below 60 m.** Frames are outside the vision window and show "REJECTED (out_of_window)" by design.

Reproduce on the DGX: `python scripts/v2/demo_navigation_real.py --site {lvs|m2020_rdcam|msl_mardi}`.
