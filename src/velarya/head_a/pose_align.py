"""Head A v3 — full 6-DoF direct (feature-metric) render-and-compare.

v1/v2 estimated a 2-D image translation, which is only valid for a nadir camera at known altitude
with north-up imagery. Real descent frames are oblique and rolled, so v3 aligns the *pose*:

    min_{R,C}  Σ_i ρ( ‖F_live(π(Rᵀ(X_i − C))) − F_ref(u_i)‖² )  +  ‖(R,C) ⊖ prior‖²_Λ

where X_i are the 3-D world points behind the reference pixels (from ``render_view``), F are
appearance-robust dense features, ρ is Huber, and Λ is the prior information (attitude from the
IMU/star tracker/CK, position from the INS). Gauss–Newton/LM on a coarse→fine pyramid. A global
image-translation search (v2 ``align_coarse_to_fine``) seeds the basin, converted to a pose correction
through the reference's 3-D points (known-attitude bearing least-squares).

Covariance = (JᵀWJ/σ̂²·κ⁻¹ + Λ)⁻¹ — the Gauss–Newton Hessian (Cramér–Rao) with a residual-correlation
inflation κ (neighbouring pixels are not independent). It is geometry-derived, never a score.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import map_coordinates, zoom

from velarya.geometry.camera import PinholeCamera
from velarya.geometry.se3 import exp_so3, log_so3, skew
from velarya.geometry.terrain import RenderedView
from velarya.head_a.features import FeatureFn, lcn_features
from velarya.head_a.render_compare import align_coarse_to_fine


@dataclass
class PoseAlignConfig:
    levels: tuple[int, ...] = (8, 4, 2, 1)  # pyramid downsample factors (coarse -> fine)
    iters: int = 12
    n_points: int = 3000  # reference pixels per level (highest feature gradient)
    huber: float = 1.0  # Huber threshold on the per-pixel residual norm (feature units)
    lm_lambda: float = 1e-3
    corr_px: float = 1.5  # residual correlation length (px) -> covariance inflation κ ≈ π·corr²
    min_points: int = 80
    search: bool = True  # global translation search to seed the basin
    search_gate_px: float = 40.0
    n_hypotheses: int = 3  # ZNCC peaks refined as competing seeds (plus the prior centre)
    ambiguity_ratio: float = 0.9  # a far hypothesis within this zncc ratio of the best => ambiguous
    ambiguity_min_m: float = 30.0


@dataclass
class PosePrior:
    """Gaussian prior on the camera pose: rotation (rotvec about R_mean, camera frame) and centre."""

    R_mean: np.ndarray
    C_mean: np.ndarray
    sigma_rot_rad: np.ndarray = field(default_factory=lambda: np.full(3, np.radians(1.0)))
    cov_C: np.ndarray = field(default_factory=lambda: np.diag([200.0**2, 200.0**2, 50.0**2]))

    def information(self) -> np.ndarray:
        L = np.zeros((6, 6))
        L[:3, :3] = np.diag(1.0 / np.maximum(self.sigma_rot_rad, 1e-9) ** 2)
        L[3:, 3:] = np.linalg.inv(self.cov_C)
        return L


@dataclass
class PoseAlignResult:
    R_wc: np.ndarray
    C: np.ndarray
    cov6: np.ndarray  # (rotvec[3], C[3]) posterior covariance
    converged: bool
    n_points: int
    zncc: float  # final normalised correlation between live and reference features (diagnostic)
    sigma_feat: float
    history: list[dict] = field(default_factory=list)
    ambiguous: bool = False
    n_hypotheses: int = 1

    @property
    def cov_pos(self) -> np.ndarray:
        return self.cov6[3:, 3:]


def _bilinear(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    return map_coordinates(img, [uv[:, 1], uv[:, 0]], order=1, mode="nearest")


def _resize(img: np.ndarray, s: float) -> np.ndarray:
    return zoom(img, s, order=1) if s != 1.0 else img


def _select_points(feat: np.ndarray, valid: np.ndarray, n: int, border: int = 2) -> np.ndarray:
    """Pick the n valid pixels with the strongest feature gradient (spread by a coarse grid NMS)."""
    g = np.zeros(feat.shape[1:])
    for c in range(feat.shape[0]):
        gy, gx = np.gradient(feat[c])
        g += gx**2 + gy**2
    m = valid.copy()
    m[:border] = m[-border:] = False
    m[:, :border] = m[:, -border:] = False
    g = np.where(m, g, -1.0)
    flat = np.argsort(g.ravel())[::-1]
    flat = flat[g.ravel()[flat] > 0][: n * 2]
    rr, cc = np.unravel_index(flat, g.shape)
    # light spatial thinning: keep at most 2 per 4x4 cell to avoid clumping on one ridge
    cell = (rr // 4) * (g.shape[1] // 4 + 1) + (cc // 4)
    _, first = np.unique(cell, return_index=True)
    keep = np.sort(first)[:n] if len(first) >= n // 2 else np.arange(min(n, len(rr)))
    return np.stack([cc[keep], rr[keep]], axis=1).astype(float)


def _zncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def translation_seeds(
    live_feat: np.ndarray, ref: RenderedView, ref_feat: np.ndarray, R_wc: np.ndarray, k: int = 3,
    nms_px: int = 8,
) -> list[np.ndarray]:
    """Global image-shift search → up to ``k`` camera-centre hypotheses (known attitude).

    The ZNCC surface gives shifts s with live(u) ≈ ref(u − s): the ref pixel u_r shows up at u_r + s in the
    live frame, i.e. the world point X(u_r) is seen along the bearing of (u_r + s). With attitude known,
    each such pair constrains the centre linearly (bearing LS), so a dense grid of pairs gives C. Real
    cross-source frames sometimes put the global maximum on a wrong peak, so the top-k peaks (NMS) are
    all returned and the caller refines each.
    """
    from velarya.head_a.render_compare import _zncc_surface
    from velarya.matching.pose_solver import position_from_bearings

    corr = _zncc_surface(live_feat[0].astype(float), ref_feat[0].astype(float))
    h, w = corr.shape
    cam = ref.camera
    vv, uu = np.mgrid[4 : cam.height - 4 : 8, 4 : cam.width - 4 : 8]
    uv_r = np.stack([uu.ravel(), vv.ravel()], 1).astype(float)
    valid_r = ref.valid[uv_r[:, 1].astype(int), uv_r[:, 0].astype(int)]
    c = corr.copy()
    out: list[np.ndarray] = []
    for _ in range(k):
        cy, cx = np.unravel_index(int(np.argmax(c)), c.shape)
        if not np.isfinite(c[cy, cx]):
            break
        c[max(0, cy - nms_px): cy + nms_px + 1, max(0, cx - nms_px): cx + nms_px + 1] = -np.inf
        s_ = np.array([cx - w // 2, cy - h // 2], float)
        if np.linalg.norm(s_) > 0.45 * min(h, w):
            continue
        uv_l = uv_r + s_
        ok = valid_r & cam.in_image(uv_l)
        if ok.sum() < 20:
            continue
        X = ref.points[uv_r[ok, 1].astype(int), uv_r[ok, 0].astype(int)]
        sol = position_from_bearings(X, cam.rays(uv_l[ok]) @ R_wc.T)
        if sol is not None:
            out.append(sol.C)
    return out


def align_pose(*args, **kwargs) -> PoseAlignResult | None:
    # numpy+Accelerate (macOS) raises spurious FP warnings inside well-conditioned matmuls
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return _align_pose(*args, **kwargs)


def _align_pose(
    live_img: np.ndarray,
    ref: RenderedView,
    prior: PosePrior,
    *,
    features: FeatureFn = lcn_features,
    cfg: PoseAlignConfig | None = None,
) -> PoseAlignResult | None:
    """Estimate the live camera pose given a reference rendered at (approximately) the prior pose."""
    cfg = cfg or PoseAlignConfig()
    cam: PinholeCamera = ref.camera
    if live_img.shape != (cam.height, cam.width):
        raise ValueError("live image must match the reference camera resolution")
    Lam = prior.information()
    R = prior.R_mean.copy()
    C = prior.C_mean.copy()

    ref_img = np.where(ref.valid, ref.image, np.nan)
    live_full = features(live_img)
    ref_full = features(ref_img)

    inits = [C]
    if cfg.search:
        for Cs in translation_seeds(live_full, ref, ref_full, R, k=cfg.n_hypotheses):
            inits.append(np.array([Cs[0], Cs[1], C[2]]))  # seed horizontal only; altitude from prior
    results = [r for r in (_refine(live_full, ref_full, ref, prior, Lam, R, Ci, cfg) for Ci in inits) if r is not None]
    if not results:
        return None
    results.sort(key=lambda r: -r.zncc)
    best = results[0]
    sig = np.sqrt(np.max(np.linalg.eigvalsh(best.cov_pos[:2, :2])))
    for other in results[1:]:
        far = np.linalg.norm(other.C[:2] - best.C[:2]) > max(3.0 * sig, cfg.ambiguity_min_m)
        if far and other.zncc > cfg.ambiguity_ratio * best.zncc:
            best.ambiguous = True
    best.n_hypotheses = len(results)
    return best


def _refine(live_full, ref_full, ref, prior, Lam, R, C, cfg) -> PoseAlignResult | None:
    cam = ref.camera
    R = R.copy()
    C = np.asarray(C, float).copy()
    history: list[dict] = []
    H_last = None
    sigma2 = 1.0
    n_used = 0
    kappa = max(1.0, np.pi * cfg.corr_px**2)
    for lvl in cfg.levels:
        s = 1.0 / lvl
        cam_l = cam.scaled(s)
        Fl = np.stack([_resize(live_full[c], s) for c in range(live_full.shape[0])])
        Fr = np.stack([_resize(ref_full[c], s) for c in range(ref_full.shape[0])])
        Fl = Fl[:, : cam_l.height, : cam_l.width]
        Fr = Fr[:, : cam_l.height, : cam_l.width]
        valid_l = _resize(ref.valid.astype(float), s)[: cam_l.height, : cam_l.width] > 0.99
        uv_r = _select_points(Fr, valid_l, cfg.n_points)
        if len(uv_r) < cfg.min_points:
            continue
        # world points behind the selected (downsampled) pixels
        full_rc = np.clip(((uv_r + 0.5) * lvl - 0.5).round().astype(int), 0, [cam.width - 1, cam.height - 1])
        X = ref.points[full_rc[:, 1], full_rc[:, 0]]
        fr = np.stack([_bilinear(Fr[c], uv_r) for c in range(Fr.shape[0])], 1)  # (N,C)
        gy_gx = [np.gradient(Fl[c]) for c in range(Fl.shape[0])]
        lam = cfg.lm_lambda

        def evaluate(R_, C_):
            p = (X - C_) @ R_  # == (R_.T @ (X - C_).T).T
            uv, front = cam_l.project(p)
            ok = front & cam_l.in_image(uv, 1.0)
            fl = np.stack([_bilinear(Fl[c], uv) for c in range(Fl.shape[0])], 1)
            r = fl - fr
            return p, uv, ok, r

        def prior_resid(R_, C_):
            return np.concatenate([log_so3(prior.R_mean.T @ R_), C_ - prior.C_mean])

        def total_cost(r, ok, w, R_, C_):
            e = np.sum(w[ok] * np.sum(r[ok] ** 2, 1)) / sigma2 / kappa
            d = prior_resid(R_, C_)
            return float(e + d @ Lam @ d)

        p, uv, ok, r = evaluate(R, C)
        for it in range(cfg.iters):
            if ok.sum() < cfg.min_points:
                break
            rn = np.sqrt(np.sum(r**2, 1))
            med = np.median(rn[ok])
            sigma2 = max((1.4826 * med) ** 2 / max(r.shape[1], 1), 1e-6)
            k = cfg.huber * np.sqrt(sigma2 * r.shape[1])
            w = np.where(rn <= k, 1.0, k / np.maximum(rn, 1e-12))
            Jp = cam_l.project_jacobian(p)  # (N,2,3)
            dp = np.concatenate([np.stack([skew(pi) for pi in p]), np.broadcast_to(-R.T, (len(p), 3, 3))], 2)
            Juv = Jp @ dp  # (N,2,6)
            H = np.zeros((6, 6))
            g = np.zeros(6)
            for c in range(Fl.shape[0]):
                gyc, gxc = gy_gx[c]
                grad = np.stack([_bilinear(gxc, uv), _bilinear(gyc, uv)], 1)  # (N,2)
                J = np.einsum("ni,nij->nj", grad, Juv)[ok]
                wc = w[ok][:, None]
                H += (J * wc).T @ J
                g += (J * wc).T @ r[ok, c]
            H /= sigma2 * kappa
            g /= sigma2 * kappa
            d0 = prior_resid(R, C)
            # prior Jacobian ≈ identity in the (rotvec, C) chart
            Ht = H + Lam
            gt = g + Lam @ d0
            cost0 = total_cost(r, ok, w, R, C)
            improved = False
            delta = np.zeros(6)
            for _ in range(6):
                try:
                    delta = -np.linalg.solve(Ht + lam * np.diag(np.diag(Ht) + 1e-9), gt)
                except np.linalg.LinAlgError:
                    break
                R_n = R @ exp_so3(delta[:3])
                C_n = C + delta[3:]
                p_n, uv_n, ok_n, r_n = evaluate(R_n, C_n)
                if ok_n.sum() >= cfg.min_points and total_cost(r_n, ok_n, w, R_n, C_n) < cost0:
                    R, C, p, uv, ok, r = R_n, C_n, p_n, uv_n, ok_n, r_n
                    lam = max(lam / 3.0, 1e-7)
                    improved = True
                    break
                lam *= 10.0
            H_last = H
            n_used = int(ok.sum())
            history.append({"level": lvl, "iter": it, "cost": cost0, "n": n_used, "lambda": lam})
            small = np.linalg.norm(delta[3:]) < 1e-3 and np.linalg.norm(delta[:3]) < 1e-7
            if not improved or small:
                break
    if H_last is None:
        return None
    cov6 = np.linalg.inv(H_last + Lam)
    # final diagnostic correlation on the finest level used
    p, uv, ok, r = evaluate(R, C)
    fl = r + fr
    z = _zncc(fl[ok].ravel(), fr[ok].ravel()) if ok.sum() > 10 else 0.0
    return PoseAlignResult(R, C, cov6, bool(len(history) > 0), n_used, z, float(np.sqrt(sigma2)), history)
