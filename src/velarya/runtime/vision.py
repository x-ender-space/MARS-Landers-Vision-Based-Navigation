"""Vision heads for the navigator. Each maps (frame, camera attitude, INS prior) -> metric fix or None.

* ``PoseAlignHead``       — v3: camera-frame render at the prior + 6-DoF direct alignment (default).
* ``MatcherHead``         — any registered matcher (zncc/sift/loftr/lightglue/roma) -> bearing LS / PnP.
* ``NadirTranslationHead``— the v1 method (north-up nadir ortho crop + 2-D shift), kept as the ablation
                            baseline so the benchmark can show what the camera model buys.
* ``CandidateSearch``     — optional coarse stage when the prior is wide: score candidate centres by
                            appearance (``score="zncc"``, no learned model) or by a supplied global
                            embedding (``embed_fn`` = the Mars FM) — the plan's P5 with/without-FM ablation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

from velarya.geometry.camera import PinholeCamera
from velarya.geometry.terrain import TerrainMap, TerrainPyramid, render_view
from velarya.head_a.features import FEATURES, lcn_features
from velarya.head_a.pose_align import PoseAlignConfig, PosePrior, align_pose
from velarya.head_a.render_compare import align_coarse_to_fine, align_translation
from velarya.matching.base import Matcher, match_to_fix
from velarya.runtime.navigator import VisionFix


def _footprint_half(camera: PinholeCamera, R_wc: np.ndarray, C: np.ndarray, ground_z: float) -> float:
    """Generous half-extent (m) of the ground footprint, for cropping the map before rendering."""
    corners = np.array([[0, 0], [camera.width - 1, 0], [0, camera.height - 1], [camera.width - 1, camera.height - 1],
                        [camera.cx, camera.cy]], float)
    d = camera.rays(corners) @ R_wc.T
    dz = np.minimum(d[:, 2], -0.05)
    t = (C[2] - ground_z) / -dz
    pts = C[None, :2] + t[:, None] * d[:, :2]
    return float(np.max(np.abs(pts - C[None, :2]))) * 1.15


def _crop_for_view(terrain: TerrainMap, camera: PinholeCamera, R_wc, C, extra_m: float) -> TerrainMap | None:
    gz = float(terrain.height(np.array(C[0]), np.array(C[1])))
    half = _footprint_half(camera, R_wc, C, gz) + extra_m
    d = camera.rays(np.array([[camera.cx, camera.cy]])) @ R_wc.T
    t = (C[2] - gz) / max(-d[0, 2], 0.05)
    cx, cy = C[0] + t * d[0, 0], C[1] + t * d[0, 1]
    return _crop(terrain, cx, cy, half, t / camera.fx)


def _crop(terrain, cx: float, cy: float, half: float, pixel_ground_m: float) -> TerrainMap | None:
    try:
        if isinstance(terrain, TerrainPyramid):
            return terrain.crop(cx, cy, half, pixel_ground_m)
        return terrain.crop(cx, cy, half)
    except ValueError:
        return None


@dataclass
class CandidateSearch:
    terrain: TerrainMap
    camera: PinholeCamera
    n_sigma: float = 3.0
    scale: float = 0.25  # low-res scoring
    trigger_ratio: float = 0.25  # run only if prior 1σ > ratio × footprint half-width
    max_candidates: int = 49
    embed_fn: Callable[[np.ndarray], np.ndarray] | None = None  # global embedding (FM); None = ZNCC

    @property
    def name(self) -> str:
        return "search_fm" if self.embed_fn is not None else "search_zncc"

    def __call__(self, image, R_wc, C_prior, cov_prior) -> np.ndarray:
        sig = float(np.sqrt(max(cov_prior[0, 0], cov_prior[1, 1])))
        gz = float(self.terrain.height(np.array(C_prior[0]), np.array(C_prior[1])))
        half = _footprint_half(self.camera, R_wc, C_prior, gz) / 1.15
        if sig < self.trigger_ratio * half:
            return C_prior
        step = max(half * 0.5, 1.0)
        k = int(np.ceil(self.n_sigma * sig / step))
        offs = np.arange(-k, k + 1) * step
        cand = [np.array([C_prior[0] + dx, C_prior[1] + dy, C_prior[2]]) for dx in offs for dy in offs
                if (dx * dx + dy * dy) <= (self.n_sigma * sig + step) ** 2]
        if len(cand) > self.max_candidates:
            idx = np.linspace(0, len(cand) - 1, self.max_candidates).round().astype(int)
            cand = [cand[i] for i in idx]
        cam_s = self.camera.scaled(self.scale)
        live_s = zoom(np.nan_to_num(image, nan=float(np.nanmean(image))), self.scale, order=1)[: cam_s.height, : cam_s.width]
        if self.embed_fn is not None:
            e_live = self.embed_fn(image)
            e_live = e_live / (np.linalg.norm(e_live) + 1e-12)
        best, best_s = C_prior, -np.inf
        for c in cand:
            sub = _crop_for_view(self.terrain, cam_s, R_wc, c, 0.0)
            if sub is None:
                continue
            ref = render_view(sub, cam_s, R_wc, c)
            if ref.coverage < 0.5:
                continue
            if self.embed_fn is not None:
                e = self.embed_fn(zoom(np.nan_to_num(ref.image, nan=float(np.nanmean(ref.image))), 1 / self.scale, order=1))
                s = float(e_live @ (e / (np.linalg.norm(e) + 1e-12)))
            else:
                s = align_translation(lcn_features(live_s)[0], lcn_features(ref.image)[0]).peak_corr
            if s > best_s:
                best, best_s = c, s
        return best


@dataclass
class PoseAlignHead:
    terrain: TerrainMap
    camera: PinholeCamera
    features: str = "lcn"
    feature_kw: dict = field(default_factory=lambda: {"sigma": 16.0, "pre_blur": 1.0})  # tuned on real cal fold
    cfg: PoseAlignConfig = field(default_factory=PoseAlignConfig)
    sigma_rot_rad: float = np.radians(0.3)
    min_zncc: float = 0.0  # real cross-source ZNCC is low even when registered; rely on covariance + χ² gate
    reject_ambiguous: bool = True
    feature_fn: Callable[[np.ndarray], np.ndarray] | None = None  # overrides ``features`` (e.g. FM channels)
    min_coverage: float = 0.6
    search: CandidateSearch | None = None
    name: str = "pose_align"

    def __call__(self, image, R_wc, C_prior, cov_prior) -> VisionFix | None:
        C0 = self.search(image, R_wc, C_prior, cov_prior) if self.search is not None else C_prior
        extra = 3.0 * float(np.sqrt(max(cov_prior[0, 0], cov_prior[1, 1])))
        sub = _crop_for_view(self.terrain, self.camera, R_wc, C0, min(extra, 2000.0))
        if sub is None:
            return None
        ref = render_view(sub, self.camera, R_wc, C0)
        if ref.coverage < self.min_coverage:
            return None
        prior = PosePrior(R_wc, np.asarray(C0, float), np.full(3, self.sigma_rot_rad), np.asarray(cov_prior, float))
        feat = self.feature_fn or partial(FEATURES[self.features], **self.feature_kw)
        res = align_pose(np.nan_to_num(image, nan=float(np.nanmean(image))), ref, prior, features=feat, cfg=self.cfg)
        if res is None or res.zncc < self.min_zncc or (self.reject_ambiguous and res.ambiguous):
            return None
        return VisionFix(res.C, res.cov_pos, self.name, res.R_wc,
                         {"zncc": res.zncc, "n": res.n_points, "searched": bool(np.any(C0 != C_prior)),
                          "hyp": res.n_hypotheses})


@dataclass
class NoiseFloorHead:
    """Adds a fitted model-error floor to any head's covariance: σ² = σ_m² + (σ_px · ground-pixel)².

    The geometric (Hessian / reprojection) covariance only knows about image noise; real frames add
    unmodelled terms (camera model residuals, map/DTM error, ground-truth error) that are fitted on the
    calibration fold by ``bench.calibrate.fit_noise_floor`` — never on test frames.
    """

    head: object
    sigma_m: float = 0.0
    sigma_px: float = 0.0
    focal_px: float = 1.0

    @property
    def name(self) -> str:
        return getattr(self.head, "name", "head")

    def __call__(self, image, R_wc, C_prior, cov_prior):
        fx = self.head(image, R_wc, C_prior, cov_prior)
        if fx is None:
            return None
        rng = max(float(C_prior[2]) - 0.0, 1.0)
        if hasattr(self.head, "terrain"):
            rng = max(float(C_prior[2] - self.head.terrain.height(np.array(C_prior[0]), np.array(C_prior[1]))), 1.0)
        var = self.sigma_m**2 + (self.sigma_px * rng / self.focal_px) ** 2
        cov = np.array(fx.cov, float).copy()
        cov[:2, :2] += np.eye(2) * var
        return VisionFix(fx.C, cov, fx.source, fx.R_wc, {**fx.diag, "floor_m": float(np.sqrt(var))})


@dataclass
class MatcherHead:
    terrain: TerrainMap
    camera: PinholeCamera
    matcher: Matcher
    full_pose: bool = False
    min_inliers: int = 12
    thresh_px: float = 3.0
    search: CandidateSearch | None = None

    @property
    def name(self) -> str:
        return f"match_{self.matcher.name}" + ("_pnp" if self.full_pose else "")

    def __call__(self, image, R_wc, C_prior, cov_prior) -> VisionFix | None:
        C0 = self.search(image, R_wc, C_prior, cov_prior) if self.search is not None else C_prior
        extra = 3.0 * float(np.sqrt(max(cov_prior[0, 0], cov_prior[1, 1])))
        sub = _crop_for_view(self.terrain, self.camera, R_wc, C0, min(extra, 2000.0))
        if sub is None:
            return None
        ref = render_view(sub, self.camera, R_wc, C0)
        if ref.coverage < 0.4:
            return None
        img = np.nan_to_num(image, nan=float(np.nanmean(image)))
        m = self.matcher.match(img, np.nan_to_num(ref.image, nan=0.0), ref.valid)
        fx = match_to_fix(m, ref, R_wc, full_pose=self.full_pose, min_inliers=self.min_inliers, thresh_px=self.thresh_px)
        if fx is None:
            return None
        return VisionFix(fx.C, fx.cov, self.name, fx.R_wc, {"matches": fx.n_matches, "inliers": fx.n_inliers})


@dataclass
class NadirTranslationHead:
    """v1 real-frame method: nadir north-up crop at the prior, high-pass, 2-D ZNCC shift (ignores attitude)."""

    terrain: TerrainMap
    camera: PinholeCamera
    feature_fn: Callable[[np.ndarray], np.ndarray] | None = None
    feat_stride_px: float = 1.0
    name: str = "nadir_translation_v1"

    def __call__(self, image, R_wc, C_prior, cov_prior) -> VisionFix | None:
        n = self.camera.width
        gz = float(self.terrain.height(np.array(C_prior[0]), np.array(C_prior[1])))
        agl = max(C_prior[2] - gz, 50.0)
        half = agl * (self.camera.cx + 0.5) / self.camera.fx
        sub = _crop(self.terrain, C_prior[0], C_prior[1], half, 2 * half / n)
        if sub is None:
            return None
        ref = zoom(sub.ortho, n / sub.ortho.shape[0], order=1)[:n, :n]
        if ref.shape != (n, n):
            return None
        gsd = 2 * half / n
        hp = lambda a: a - gaussian_filter(a, 12)  # noqa: E731
        live = np.nan_to_num(image, nan=float(np.nanmean(image)))
        if self.feature_fn is not None:
            a = align_coarse_to_fine(hp(live), hp(ref), live_feat=self.feature_fn(live), ref_feat=self.feature_fn(ref),
                                     feat_stride_px=self.feat_stride_px, gate_px=50.0)
        else:
            a = align_coarse_to_fine(hp(live), hp(ref))
        est = np.array([a.shift_xy_px[0], -a.shift_xy_px[1]]) * gsd
        if np.linalg.norm(est) > 0.5 * gsd * n:
            return None
        C = np.array([C_prior[0] - est[0], C_prior[1] - est[1], C_prior[2]])
        cov = np.diag([max(a.cov_px[0, 0] * gsd**2, 25.0), max(a.cov_px[1, 1] * gsd**2, 25.0), 1e6])
        return VisionFix(C, cov, self.name, None, {"peak": a.peak_corr})
