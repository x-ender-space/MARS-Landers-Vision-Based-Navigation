# Mars TRN — capabilities demo kit

Visual demonstration of the Mars terrain-relative navigation + precision-landing stack. All generated on
the DGX from the real Jezero DTM, 25 cm HiRISE ortho, NAIF SPICE geometry, and the real M2020 LVS frames;
the navigation/landing numbers come from the package GN&C (ESKF INS + guidance + propulsion), not mock-ups.

## Watch this first
- **`capabilities_reel.mp4`** (~62 s) — the whole story in one clip: descent flythrough → how the fix is
  computed (FM embedding match) → navigation correcting itself → 1000-trial landing ellipse → hazard
  detection.

## Individual pieces
- **`navigation_demo.mp4`** (the core "it corrects itself") — one powered descent from 2.5 km. The INS
  estimate (red) starts ~150 m off the truth (green) with 420 m 3σ uncertainty; each vision/MARCONI/radar
  fix snaps it back, the uncertainty ellipse collapses to a few metres, and it lands 0.8 m from the
  aimpoint at 1.2 m/s. Three panels: top-down map, nav-error vs altitude, 3σ-uncertainty vs time.
- **`embedding_match.mp4`** (the "based on what" — the mechanism behind every fix) — left: the live
  descent frame; right: the reference map (25 cm ortho) with the **FM embedding-similarity heatmap**, the
  true location (green ✕), the FM peak = position fix (red ○), the coarse prior (white +), and the yellow
  correction vector prior→fix. The Foundation Model embeds the image and we match it against candidate
  map locations; the best match is the fix. Across the descent the match sharpens from a broad region
  prior (≈660 m at 5.9 km) to a metric fix (≈45–57 m at 1.2–2 km) — which is why the filter fuses the FM
  fix progressively rather than trusting it alone high up. ('Live' frame is our render of the pose; the
  real-frame cross-modal case is the harder one quantified separately at ≈160 m with public data.)
- **`descent_flythrough.mp4`** — our render (left) vs the real M2020 LVS frame (right) at every real
  descent pose from 11 km down to 172 m. Same terrain, frame by frame (render-vs-real FM cosine 0.76–0.83).
  Note: the flythrough renders axis-aligned, so there is an in-plane rotation vs the real frame's rover
  roll — the features correspond; exact angular alignment is done in the orthomatch path with CK attitude.
- **`montecarlo_ellipse.png`** — 1000 dispersed EDL trials: touchdown scatter about the aimpoint,
  vision-available (blue, tight) vs vision-outage (orange, graceful), P50/P90/P99 circles. 98.8 % success,
  P50 0.9 m / P90 2.2 m / P99 3.4 m (vision available).
- **`render_hazard_scene.png`** — 3D hazard scene: 400 procedural rocks on a real DTM crop with Hapke
  shading + ray-marched cast shadows (left), and the HDA hazard map that flags 97.7 % of them (right).
- **`render_hazard_sites.png`** — the same render with selected safe landing sites marked (green).

## Reproduce
On the DGX (`/mnt/mars-trn/code/velarya`, `PYTHONPATH=src` or `src:scripts`):
- `scripts/demo_navigation.py` → navigation_demo.mp4
- `scripts/demo_embedding_match.py` → embedding_match.mp4
- `scripts/demo_descent_flythrough.py` → descent_flythrough.mp4
- `scripts/demo_montecarlo_ellipse.py` → montecarlo_ellipse.png
- `scripts/render_hazard_scene.py` → render_hazard_scene.png / render_hazard_sites.png
- reel: ffmpeg concat of the four (see session notes).
