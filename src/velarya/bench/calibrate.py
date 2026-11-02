"""Camera self-calibration on a calibration split (the LCAM model is not public).

v1 estimated only a boresight tilt and assumed a fixed footprint constant. Here three unknowns are
recovered from frames with SPICE-true position and CK attitude, then *frozen* and evaluated on the
held-out split:
  1. image orientation of the released PNGs vs the camera frame (8-element dihedral group),
  2. field of view (focal length),
  3. camera mounting rotation (camera ↔ rover-frame/CK alignment) — the residual rotation of a
     rotation-only pose alignment at the true position, averaged robustly on SO(3).
This is the camera–IMU alignment a mission calibrates pre-flight; doing it on a disjoint split keeps the
test numbers honest.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import zoom

from velarya.bench.dataset import BenchSequence
from velarya.geometry.camera import PinholeCamera
from velarya.geometry.se3 import exp_so3, log_so3
from velarya.geometry.terrain import render_view
from velarya.head_a.features import lcn_features
from velarya.head_a.pose_align import PoseAlignConfig, PosePrior, align_pose
from velarya.head_a.render_compare import align_translation
from velarya.runtime.vision import _crop_for_view


def orient(img: np.ndarray, k: int, flip: bool) -> np.ndarray:
    a = np.fliplr(img) if flip else img
    return np.ascontiguousarray(np.rot90(a, k))


def resize_to(img: np.ndarray, cam: PinholeCamera) -> np.ndarray:
    if img.shape == (cam.height, cam.width):
        return img
    out = zoom(img, (cam.height / img.shape[0], cam.width / img.shape[1]), order=1)
    return out[: cam.height, : cam.width]


@dataclass
class CameraCalibration:
    fov_deg: float
    rot90: int = 0
    flip: bool = False
    R_mount: np.ndarray = field(default_factory=lambda: np.eye(3))  # R_wc = R_wc_nav @ R_mount
    score: float = float("nan")
    log: list[dict] = field(default_factory=list)

    def camera(self, width: int, height: int | None = None) -> PinholeCamera:
        return PinholeCamera.from_fov(self.fov_deg, width, height)

    def image(self, img: np.ndarray, cam: PinholeCamera) -> np.ndarray:
        return resize_to(orient(img, self.rot90, self.flip), cam)

    def attitude(self, R_nav: np.ndarray) -> np.ndarray:
        return R_nav @ self.R_mount

    def to_dict(self) -> dict:
        return {"fov_deg": self.fov_deg, "rot90": self.rot90, "flip": self.flip,
                "mount_rotvec_deg": np.degrees(log_so3(self.R_mount)).tolist(), "score": self.score}


def _shift_score(seq: BenchSequence, idx: list[int], cam: PinholeCamera, k: int, flip: bool,
                 R_mount: np.ndarray) -> float:
    """Mean translation-tolerant ZNCC between oriented live frames and truth-pose renders."""
    sc = []
    for i in idx:
        f = seq.frames[i]
        R = f.R_wc_nav @ R_mount
        sub = _crop_for_view(seq.terrain, cam, R, f.C_true, 0.0)
        if sub is None:
            continue
        ref = render_view(sub, cam, R, f.C_true)
        if ref.coverage < 0.6:
            continue
        live = resize_to(orient(f.image, k, flip), cam)
        sc.append(align_translation(lcn_features(live)[0], lcn_features(ref.image)[0]).peak_corr)
    return float(np.mean(sc)) if sc else -1.0


def estimate_mount(seq: BenchSequence, idx: list[int], cam: PinholeCamera, k: int, flip: bool,
                   R_mount0: np.ndarray, iters: int = 2) -> tuple[np.ndarray, float, int]:
    """Robust SO(3) mean of rotation-only alignment residuals at the true position."""
    R_mount = R_mount0.copy()
    z_mean, n = 0.0, 0
    cfg = PoseAlignConfig(search=False, levels=(4, 2, 1), iters=10)
    for _ in range(iters):
        resid, zs = [], []
        for i in idx:
            f = seq.frames[i]
            R0 = f.R_wc_nav @ R_mount
            sub = _crop_for_view(seq.terrain, cam, R0, f.C_true, 0.0)
            if sub is None:
                continue
            ref = render_view(sub, cam, R0, f.C_true)
            if ref.coverage < 0.6:
                continue
            live = resize_to(orient(f.image, k, flip), cam)
            prior = PosePrior(R0, f.C_true, np.full(3, np.radians(5.0)), np.eye(3) * 0.25)
            res = align_pose(live, ref, prior, cfg=cfg)
            if res is None or res.zncc < 0.2:
                continue
            resid.append(log_so3(R0.T @ res.R_wc))
            zs.append(res.zncc)
        if not resid:
            break
        d = np.median(np.asarray(resid), axis=0)
        R_mount = R_mount @ exp_so3(d)
        z_mean, n = float(np.mean(zs)), len(resid)
    return R_mount, z_mean, n


def calibrate_camera(
    seq: BenchSequence,
    idx: list[int],
    *,
    width: int,
    fov_grid: tuple[float, ...] = (50, 60, 70, 80, 90),
    fine_step: float = 2.0,
    search_orientation: bool = True,
    max_frames: int = 12,
) -> CameraCalibration:
    idx = list(idx)
    if len(idx) > max_frames:
        idx = [idx[j] for j in np.linspace(0, len(idx) - 1, max_frames).round().astype(int)]
    log: list[dict] = []
    dihedral = [(k, fl) for fl in (False, True) for k in range(4)] if search_orientation else [(0, False)]
    best = (-2.0, 0, False, fov_grid[0])
    for fov in fov_grid:
        cam = PinholeCamera.from_fov(fov, width)
        for k, fl in dihedral:
            s = _shift_score(seq, idx, cam, k, fl, np.eye(3))
            log.append({"stage": "coarse", "fov": fov, "rot90": k, "flip": fl, "score": s})
            if s > best[0]:
                best = (s, k, fl, fov)
    _, k, fl, fov = best
    # fine FOV around the coarse optimum
    for f2 in np.arange(fov - 2 * fine_step * 2, fov + 2 * fine_step * 2 + 1e-9, fine_step):
        if f2 <= 10:
            continue
        s = _shift_score(seq, idx, PinholeCamera.from_fov(f2, width), k, fl, np.eye(3))
        log.append({"stage": "fine", "fov": float(f2), "score": s})
        if s > best[0]:
            best = (s, k, fl, float(f2))
    _, k, fl, fov = best
    cam = PinholeCamera.from_fov(fov, width)
    R_mount, z, n = estimate_mount(seq, idx, cam, k, fl, np.eye(3))
    log.append({"stage": "mount", "n": n, "zncc": z, "rotvec_deg": np.degrees(log_so3(R_mount)).tolist()})
    return CameraCalibration(float(fov), int(k), bool(fl), R_mount, float(best[0]), log)


def fit_noise_floor(seq: BenchSequence, idx: list[int], calib: CameraCalibration, head, *,
                    prior_sigma_h: float = 150.0, seeds: int = 1) -> tuple[float, float, list[tuple]]:
    """Fit (σ_m, σ_px) of the unmodelled error on the CALIBRATION fold.

    Runs ``head`` from dispersed priors on calibration frames and fits per-axis error variance
    e²/2 ≈ σ_m² + σ_px²·g² + σ_claimed² (g = ground pixel size) by non-negative least squares on the
    excess over the head's own claimed variance. Gross outliers (> 5× robust scale) are excluded so the
    floor describes the nominal error, not the failure tail the gate must catch.
    """
    from scipy.optimize import nnls

    from velarya.bench.runner import run_single_frame

    rows = run_single_frame(seq, head, idx, calib, prior_sigma_h=prior_sigma_h, seeds=seeds)
    fx = [r for r in rows if r.status == "fix"]
    if len(fx) < 4:
        return 0.0, 0.0, []
    e2 = np.array([r.err_h**2 / 2 for r in fx])
    claimed = np.array([r.sigma_h**2 for r in fx])
    g = np.array([r.agl / seq.camera.fx for r in fx])
    scale = np.median(np.sqrt(e2))
    keep = np.sqrt(e2) < 5 * max(scale, 1e-6)
    y = np.clip(e2[keep] - claimed[keep], 0, None)
    A = np.c_[np.ones(keep.sum()), g[keep] ** 2]
    coef, _ = nnls(A, y)
    return float(np.sqrt(coef[0])), float(np.sqrt(coef[1])), [(r.agl, r.err_h, r.sigma_h) for r in fx]
