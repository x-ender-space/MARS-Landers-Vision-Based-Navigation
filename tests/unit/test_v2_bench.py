"""Real-frame benchmark machinery on synthetic sequences (plumbing only — is_real=False)."""

import warnings

import numpy as np
import pytest

from velarya.bench.calibrate import calibrate_camera
from velarya.bench.runner import (
    FrameResult,
    SequenceConfig,
    run_sequence,
    run_single_frame,
    summarize,
)
from velarya.bench.synthetic import make_sequence
from velarya.runtime.vision import CandidateSearch, NadirTranslationHead, PoseAlignHead

warnings.filterwarnings("ignore", category=RuntimeWarning)


@pytest.fixture(scope="module")
def seq():
    return make_sequence(n_frames=8, width=160, fov_deg=60, true_fov_deg=66, mount_err_rad=np.radians([0.8, -0.6, 1.5]),
                         image_rot90=1, tilt_deg=0, seed=2)


def test_calibration_recovers_camera_errors(seq):
    cal, _ = seq.split(0)
    c = calibrate_camera(seq, cal, width=160, fov_grid=(55, 60, 65, 70))
    assert abs(c.fov_deg - 66) <= 2.0
    assert c.rot90 == 3 and not c.flip  # inverse of the injected rot90(…, 1)
    rv = np.degrees(c.to_dict()["mount_rotvec_deg"]) if False else np.array(c.to_dict()["mount_rotvec_deg"])
    assert np.linalg.norm(rv - np.array([0.8, -0.6, 1.5])) < 0.5


def test_v3_beats_v1_under_rotation_and_reports_honestly(seq):
    cal, test = seq.split(0)
    c = calibrate_camera(seq, cal, width=160, fov_grid=(60, 65, 70))
    seq.camera = c.camera(160)
    m3 = summarize(run_single_frame(seq, PoseAlignHead(seq.terrain, seq.camera), test, c, prior_sigma_h=60, seeds=2))
    m1 = summarize(run_single_frame(seq, NadirTranslationHead(seq.terrain, seq.camera), test, c, prior_sigma_h=60, seeds=2))
    assert m3["fix_rate"] >= 0.75 and m3["median_m"] < 10.0
    assert m3["confident_wrong_rate"] == 0.0
    assert m1.get("median_m", 1e9) > 5 * m3["median_m"]  # the v1 north-up nadir method fails with roll


def test_summary_bins_and_rates():
    rows = [FrameResult(0, 0, 300.0, "fix", 100.0, 5.0, 2.0, 6.0), FrameResult(1, 0, 2000.0, "silent", 100.0),
            FrameResult(2, 0, 2500.0, "fix", 100.0, 400.0, 3.0, 1e4)]
    m = summarize(rows)
    assert m["fix_rate"] == pytest.approx(2 / 3)
    assert m["confident_wrong_rate"] == pytest.approx(0.5)
    assert set(m["by_altitude"]) == {"60-500m", "1500-4000m"}


def test_candidate_search_recovers_wide_prior():
    s = make_sequence(n_frames=2, width=128, fov_deg=60, tilt_deg=0, seed=4, alt_range=(700, 700))
    f = s.frames[0]
    search = CandidateSearch(s.terrain, s.camera, n_sigma=2.5)
    C0 = f.C_true + np.array([350.0, -250.0, 0.0])
    C = search(f.image, f.R_wc_nav, C0, np.diag([250.0**2, 250.0**2, 100.0]))
    assert np.linalg.norm(C[:2] - f.C_true[:2]) < np.linalg.norm(C0[:2] - f.C_true[:2]) / 2


def test_sequence_replay_runs(seq):
    s = make_sequence(n_frames=6, width=128, fov_deg=60, tilt_deg=0, seed=6, alt_range=(1200, 500))
    # straight-line truth through the frames, 10 Hz
    t = np.arange(0, 6.01, 0.1)
    P = np.c_[np.interp(t, [f.t for f in s.frames], [f.C_true[0] for f in s.frames]),
              np.interp(t, [f.t for f in s.frames], [f.C_true[1] for f in s.frames]),
              np.interp(t, [f.t for f in s.frames], [f.C_true[2] for f in s.frames])]
    s.t_truth, s.P_truth, s.V_truth = t, P, np.gradient(P, 0.1, axis=0)
    out = run_sequence(s, PoseAlignHead(s.terrain, s.camera), None, SequenceConfig(prior_sigma_h=60))
    assert out["vision_attempts"] == 6
    assert out["vision_accepted"] >= 1


def test_calibration_handles_non_square_rotated_images():
    s = make_sequence(n_frames=6, width=160, fov_deg=60, tilt_deg=0, seed=8)
    from velarya.geometry import PinholeCamera
    from velarya.geometry.terrain import render_view
    cam_t = PinholeCamera.from_fov(62, 160, 120)
    for f in s.frames:  # re-render as 160x120 frames, stored rotated by 90°
        f.image = np.rot90(np.nan_to_num(render_view(s.terrain, cam_t, f.R_wc_nav, f.C_true).image, nan=0.5), 1).copy()
    cal, _ = s.split(0)
    c = calibrate_camera(s, cal, width=160, fov_grid=(56, 60, 64, 68))
    assert c.rot90 == 3 and abs(c.aspect - 0.75) < 1e-6 and abs(c.fov_deg - 62) <= 2
    assert c.camera(160).height == 120 and c.image(s.frames[0].image, c.camera(160)).shape == (120, 160)
