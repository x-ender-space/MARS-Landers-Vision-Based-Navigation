# Mars TRN — V&V, Requirements Traceability & TRL Roadmap

**Purpose.** This document marks the transition from *research* to *applicable system*. It states the
descent-navigation requirements, traces each to the component that implements it and the test/validation
that demonstrates it, gives an honest Technology Readiness Level (TRL) assessment, and lays out the
engineering ladder to TRL 5–6 (flight-applicable). It is the answer to "where does this stop being a
research project and become something you could fly," and it is written to address the ESA TEB concerns
on the FORGE proposal on their technical merits.

Companion docs: `PROGRAM_STATUS_AND_THEORY.md` (full stack + academic basis), `FM_IMPROVEMENT_PROGRAM.md`
(experiments + measured results), `ARTIFACT_MANIFEST.md` (checksummed checkpoints/kernels/data).

---

## 1. System under validation

A Mars EDL terrain-relative navigation + precision-landing stack on a **frozen Foundation Model** coarse
region prior, with a metric navigation layer fused through an error-state INS:

```
FM prior (coarse region, ~tens of km)                [frozen ViT-L/14 DINOv2+iBOT, descent-aug]
   └─> Head A render-and-compare (coarse→fine)        metric horizontal fix
   └─> Head B crater-PnP (phase-aware)                metric fix where craters resolve
   └─> ErrorStateINS (15-state ESKF)                  strapdown IMU + all aiding, Joseph form
         ├ RDA (Ka Doppler altimeter)                 velocity + altitude
         ├ MARCONI (relay constellation)              horizontal pseudorange
         ├ altimeter / sun / star                     altitude / attitude
         └ FDIR                                        IMU-sat gate, NIS gate, isolation
   └─> HDA (slope/roughness/safe-site)                hazard map + aimpoint
   └─> Guidance (ZEM/ZEV + terminal) + Propulsion     fuel/throttle-limited maneuver
```

Every block is a standalone, unit-tested module (`src/velarya/…`); each can be used on its own.

---

## 2. Requirements traceability matrix

Requirement IDs are provisional (NAV-*, LAND-*, FDIR-*, VER-*). "Demonstrated by" cites the executable
test or validation run; "Status" is an honest verdict.

| ID | Requirement | Implemented by | Demonstrated by | Status |
|---|---|---|---|---|
| NAV-01 | Provide a coarse region prior from a single descent image | frozen FM (`fm_mars_dinov2_descent_step1500_RC.pt`) | `eval_fm_*`, `eval_trn_prior` | ✔ validated (region-level; FM is a prior, not a metric fix) |
| NAV-02 | Metric horizontal fix by render-and-compare | Head A v2 (`head_a`) | `eval_head_a`, `rehearse_trn_v2` | ✔ 2.7 m / 92 % (synthetic); real-LVS 160 m (public-data ceiling) |
| NAV-03 | Gross-error rejection on vision fix | gross-error gate | `eval_head_a_nees` | ✔ P(gross) < 1e-4 |
| NAV-04 | Fuse IMU + all aiding into one state, calibrated covariance | `estimator/ins.py` ESKF | `test_ins*`, `rehearse_full_edl` | ✔ NEES-calibrated; 643 m→0.5 m full chain |
| NAV-05 | Survive comms/entry blackout on IMU alone, recover after | ESKF predict + cap 1e9 | `rehearse_full_edl` | ✔ 530 m IMU-only through blackout, recovers on MARCONI |
| NAV-06 | Velocity + altitude from radar in terminal phase | `landing/rda.py` | `test_edl_sensors` | ✔ |
| LAND-01 | Hazard map (slope/roughness) + safe-site selection | `landing/hazard.py` | `test_hazard`, `hda_jezero_dtm` | ✔ on real Jezero DTM |
| LAND-02 | HDA-aware divert to nearest safe reachable site | `landing/guidance.py` `choose_aimpoint` | `test_guidance`, MC (30 % divert) | ✔ |
| LAND-03 | Soft precision touchdown within budget | ZEM/ZEV + terminal + propulsion | `montecarlo_edl.py` | ✔ **98.8 %** < 50 m, P99 ellipse 3.4 m (vision avail.) |
| LAND-04 | Fuel-feasible across dispersions | `landing/propulsion.py` | `montecarlo_edl.py` | ✔ worst-case 43 % margin, 0 fuel-aborts/1000 |
| FDIR-01 | Detect IMU saturation (Schiaparelli failure mode) | `landing/fdir.py` `imu_saturated` | `test_edl_sensors` | ✔ |
| FDIR-02 | Gate faulty measurements (chi-square) + isolate | `fdir.py` `nis_gate`, `SensorHealth` | MC robustness slices | ✔ degraded-IMU 100 %, vision-outage 87 % |
| VER-01 | Physically-faithful synthetic imagery (regolith BRDF, cast shadows, rocks) | torch DTM+Hapke renderer + shadows + rocks | `render_dtm_hirise_albedo.py`, `render_hazard_scene.py` | ✔ render-vs-**real** FM cosine 0.76–0.83; rock HDA recall 97.7 % |
| VER-02 | Monte-Carlo dispersion campaign → landing statistics | `montecarlo_edl.py` | `results/montecarlo_edl_1000.txt` | ✔ 1000 trials |
| VER-03 | Independent-renderer cross-check | real M2020 LVS frames (86) | `validate_m2020_*` | ◑ real-data cross-check done; SISPO/CORTO needs x86+Blender |

Legend: ✔ demonstrated · ◑ partial / public-data-limited.

---

## 3. Honest validation status (what is proven vs assumed)

- **Proven in closed loop, dispersed:** the full entry→touchdown GN&C lands softly within a sub-4 m
  (P99) ellipse in 98.8 % of 1000 dispersed trials **with the vision-TRN sensor-error model** (own-camera
  σ≈2 m). Graceful degradation (vision-outage still lands) and fuel feasibility are demonstrated.
- **Proven against real flight data:** render-vs-real FM similarity (0.76–0.83) on 86 real M2020 LVS
  frames; real-LVS metric TRN reaches ~160 m with public data (the limit is the non-public M2020 CAHVORE
  camera model, **not** our method — our own lander flies our own calibrated camera).
- **Modelled, not yet flight-proven:** the vision-TRN accuracy inside the MC is a *sensor-error model*
  calibrated from the render/real experiments, not a per-frame render in every one of the 1000 trials
  (that is the HIL step below). Aerodynamics are 3-DoF; no flexible-body, no real actuator dynamics, no
  radiation-tolerant timing. These are TRL-5/6 engineering items, listed next — not research unknowns.

---

## 4. TRL assessment

| | |
|---|---|
| **Today** | **TRL 3→4.** Analytical + experimental proof of concept; components validated in a representative software environment (real DTM, real SPICE geometry, real LVS imagery, dispersed closed-loop MC). |
| **"Applicable" = TRL 5–6** | Components validated in a *relevant* environment (TRL 5) and a system/subsystem model demonstrated in a relevant environment (TRL 6) — i.e. a specific lander, our own calibrated sensors, hardware-in-the-loop, and formal V&V. |

The research questions are answered. What remains is **qualification engineering**, which is schedulable
and fundable, not open-ended science.

---

## 5. Ladder to TRL 5–6 (what "it can fly" requires)

1. **Target vehicle + sensor suite frozen.** Pick the lander; specify the descent camera, IMU grade, radar
   altimeter, star tracker. Replace modelled sensor params with datasheet/calibrated values. *(spec task)*
2. **Own-camera closed-loop sim.** Render every MC trial through the v1.3 Hapke+25 cm-ortho renderer with
   *our* camera model (not a sensor-error surrogate) → per-frame TRN in the loop. Removes the main
   modelling assumption in §3. *(have renderer + MC; wire them together)*
3. **Independent-renderer validation.** Stand up SISPO or CORTO on an x86+Blender host and cross-render
   the same trajectories; confirm the result is renderer-independent. *(needs x86 box; aarch64 GB10 can't)*
4. **6-DoF + actuator/aero fidelity.** Upgrade 3-DoF entry to 6-DoF with flexible modes, thruster/valve
   dynamics, parachute inflation loads. *(GN&C engineering)*
5. **Processor-in-the-loop (PIL) / HIL.** Port the flight path to the target processor; measure real timing
   and determinism against the 29 ms latency proxy; run the MC on the flight computer. *(needs flight HW)*
6. **Flight-grade software + V&V.** Coding standard (MISRA/JPL), deterministic no-alloc inner loop, full
   requirement-based test coverage, independent V&V, FMEA/FDIR audit. *(software qualification)*
7. **Field tests.** Helicopter/drone descent or sounding-rocket drop with the real camera over
   Mars-analog terrain; close the loop end-to-end on real hardware. *(campaign)*

Steps 1–3 are reachable now with assets in hand (renderer, MC harness, real DTM/ortho/LVS); 4–7 need a
vehicle program, flight hardware, and a field campaign.

---

## 6. Mapping to the ESA TEB concerns (technical)

| TEB concern (technical) | How this stack addresses it |
|---|---|
| FM is a region prior, not a metric localizer | Explicitly architected so — metric accuracy comes from Head A/B + ESKF, not the FM; traced NAV-01 vs NAV-02/04 |
| Sim-to-real / cross-modal gap unquantified | Quantified: render-vs-real FM cosine 0.76–0.83; real-LVS TRN ~160 m with public data; v1.3 ortho closes part of it (§9l) |
| No end-to-end descent demonstration | `rehearse_full_edl` (643 m→0.5 m) + 1000-trial MC (98.8 %, sub-4 m ellipse) |
| Robustness / failure modes not shown | FDIR for the Schiaparelli IMU-saturation mode; MC robustness slices (vision-outage 87 %, degraded-IMU 100 %) |
| Data dependency on partner | All data public (UCLA/GALE DEM archive, USGS HiRISE/CTX, NAIF SPICE, M2020 LVS) — see §9 of program doc |
| Tooling dependency (PANGU) | Open path: own torch+Hapke renderer (unique regolith BRDF) + real-LVS validation; no PANGU required |

---

## 7. Reproducibility

- MC campaign: `PYTHONPATH=src .venv/bin/python scripts/montecarlo_edl.py 1000` (laptop, ~91 s) →
  `results/montecarlo_edl_1000.txt`.
- Renderer: `PYTHONPATH=src .venv/bin/python scripts/render_dtm_hirise_albedo.py --agl <m>` (DGX; needs
  the 25 cm ortho + DTM + SPICE kernels, all checksummed in `ARTIFACT_MANIFEST.md`).
- Full chain: `scripts/rehearse_full_edl.py`. Unit tests: `pytest` (landing + estimator suites).
