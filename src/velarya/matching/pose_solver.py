"""Metric pose from 2-D↔3-D correspondences (matcher → map points), with honest covariance.

Two solvers, both RANSAC-robust:
  * ``position_from_bearings`` — attitude KNOWN (IMU/star tracker/CK): each bearing b to a map point X
    gives the linear constraint (I − bbᵀ)(X − C) = 0, so C is a 3-unknown weighted least squares and a
    2-correspondence minimal set. This is the right solver for descent TRN, where attitude is far
    better known than position.
  * ``solve_pnp`` — full 6-DoF (DLT seed + Gauss–Newton), for when attitude is not trusted.

Covariances come from the normal equations scaled by the inlier reprojection noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from velarya.geometry.camera import PinholeCamera
from velarya.geometry.se3 import exp_so3, skew


@dataclass
class PositionSolution:
    C: np.ndarray
    cov: np.ndarray  # (3,3) m²
    inliers: np.ndarray  # bool mask
    sigma_rad: float  # inlier angular residual (1σ)


def _bearing_ls(X: np.ndarray, b: np.ndarray, w: np.ndarray) -> np.ndarray | None:
    A = np.zeros((3, 3))
    y = np.zeros(3)
    for Xi, bi, wi in zip(X, b, w, strict=False):
        P = np.eye(3) - np.outer(bi, bi)
        A += wi * P
        y += wi * P @ Xi
    if np.linalg.cond(A) > 1e12:
        return None
    return np.linalg.solve(A, y)


def _angular_resid(X: np.ndarray, b: np.ndarray, C: np.ndarray) -> np.ndarray:
    d = X - C
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    return np.arccos(np.clip(np.sum(d * b, 1), -1.0, 1.0))


def position_from_bearings(
    X: np.ndarray,
    b_world: np.ndarray,
    *,
    ransac_iters: int = 200,
    thresh_rad: float | None = None,
    sigma_px_rad: float = 1e-3,
    seed: int = 0,
) -> PositionSolution | None:
    """Camera centre from world points X (N,3) and unit world bearings b (N,3) with known attitude."""
    X = np.asarray(X, float)
    b = np.asarray(b_world, float)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    n = len(X)
    if n < 2:
        return None
    rng = np.random.default_rng(seed)
    best = None
    best_cnt = -1
    if thresh_rad is None:
        thresh_rad = 5.0 * sigma_px_rad
    for _ in range(ransac_iters if n > 2 else 1):
        idx = rng.choice(n, 2, replace=False) if n > 2 else np.arange(2)
        C = _bearing_ls(X[idx], b[idx], np.ones(2))
        if C is None:
            continue
        res = _angular_resid(X, b, C)
        cnt = int((res < thresh_rad).sum())
        if cnt > best_cnt:
            best, best_cnt = C, cnt
    if best is None or best_cnt < 2:
        return None
    C = best
    inl = _angular_resid(X, b, C) < thresh_rad
    for _ in range(3):  # IRLS refinement on inliers; weight ∝ 1/range² (angular noise -> metric)
        rng_m = np.linalg.norm(X[inl] - C, axis=1)
        Cn = _bearing_ls(X[inl], b[inl], 1.0 / np.maximum(rng_m, 1.0) ** 2)
        if Cn is None:
            break
        C = Cn
        inl = _angular_resid(X, b, C) < thresh_rad
        if inl.sum() < 2:
            return None
    res = _angular_resid(X[inl], b[inl], C)
    dof = max(int(inl.sum()) * 2 - 3, 1)
    sig = float(max(np.sqrt(np.sum(res**2) / dof), sigma_px_rad * 0.5))  # 0.5 px floor: render/resampling systematics
    # covariance: (Σ P_i / (σ² r_i²))^-1
    A = np.zeros((3, 3))
    for Xi, bi in zip(X[inl], b[inl], strict=False):
        r = max(np.linalg.norm(Xi - C), 1.0)
        A += (np.eye(3) - np.outer(bi, bi)) / (sig * r) ** 2
    cov = np.linalg.pinv(A)
    return PositionSolution(C, cov, inl, sig)


@dataclass
class PnPSolution:
    R_wc: np.ndarray
    C: np.ndarray
    cov6: np.ndarray  # (rotvec, C)
    inliers: np.ndarray
    sigma_px: float


def _dlt(X: np.ndarray, uv: np.ndarray, cam: PinholeCamera) -> tuple[np.ndarray, np.ndarray] | None:
    xn = np.c_[(uv[:, 0] - cam.cx) / cam.fx, (uv[:, 1] - cam.cy) / cam.fy]
    mu = X.mean(0)
    sc = np.sqrt(((X - mu) ** 2).sum(1).mean()) + 1e-9
    Xs = (X - mu) / sc
    rows = []
    for (x, y, z), (u, v) in zip(Xs, xn, strict=False):
        rows.append([x, y, z, 1, 0, 0, 0, 0, -u * x, -u * y, -u * z, -u])
        rows.append([0, 0, 0, 0, x, y, z, 1, -v * x, -v * y, -v * z, -v])
    _, _, Vt = np.linalg.svd(np.asarray(rows))
    P = Vt[-1].reshape(3, 4)
    M = P[:, :3]
    U, S, Vt2 = np.linalg.svd(M)
    Rcw = U @ Vt2
    s = S.mean()
    t = P[:, 3] / s
    if np.linalg.det(Rcw) < 0:
        Rcw, t = -Rcw, -t
    # ensure points in front
    if np.median((Xs @ Rcw.T + t)[:, 2]) < 0:
        Rcw, t = -Rcw, -t
        if np.linalg.det(Rcw) < 0:
            return None
    R_wc = Rcw.T
    C_s = -R_wc @ t
    return R_wc, C_s * sc + mu


def _reproj(X, uv, cam, R, C):
    p = (X - C) @ R
    pr, ok = cam.project(p)
    return pr - uv, p, ok


def _gn_refine(X, uv, cam, R, C, iters=10):
    for _ in range(iters):
        e, p, ok = _reproj(X, uv, cam, R, C)
        Jp = cam.project_jacobian(p)
        dp = np.concatenate([np.stack([skew(pi) for pi in p]), np.broadcast_to(-R.T, (len(p), 3, 3))], 2)
        J = (Jp @ dp).reshape(-1, 6)
        H = J.T @ J
        g = J.T @ e.reshape(-1)
        try:
            d = -np.linalg.solve(H + 1e-9 * np.eye(6), g)
        except np.linalg.LinAlgError:
            break
        R = R @ exp_so3(d[:3])
        C = C + d[3:]
        if np.linalg.norm(d) < 1e-9:
            break
    return R, C


def solve_pnp(
    X: np.ndarray,
    uv: np.ndarray,
    cam: PinholeCamera,
    *,
    ransac_iters: int = 300,
    thresh_px: float = 3.0,
    seed: int = 0,
) -> PnPSolution | None:
    X = np.asarray(X, float)
    uv = np.asarray(uv, float)
    n = len(X)
    if n < 6:
        return None
    rng = np.random.default_rng(seed)
    best, best_cnt = None, -1
    for _ in range(ransac_iters):
        idx = rng.choice(n, 6, replace=False)
        sol = _dlt(X[idx], uv[idx], cam)
        if sol is None:
            continue
        e, _, ok = _reproj(X, uv, cam, *sol)
        cnt = int(((np.linalg.norm(e, axis=1) < thresh_px) & ok).sum())
        if cnt > best_cnt:
            best, best_cnt = sol, cnt
    if best is None or best_cnt < 6:
        return None
    R, C = best
    inl = np.zeros(n, bool)
    for _ in range(3):
        e, _, ok = _reproj(X, uv, cam, R, C)
        inl = (np.linalg.norm(e, axis=1) < thresh_px) & ok
        if inl.sum() < 6:
            return None
        R, C = _gn_refine(X[inl], uv[inl], cam, R, C)
    e, p, _ = _reproj(X[inl], uv[inl], cam, R, C)
    dof = max(2 * int(inl.sum()) - 6, 1)
    sig = float(max(np.sqrt((e**2).sum() / dof), 0.1))
    Jp = cam.project_jacobian(p)
    dp = np.concatenate([np.stack([skew(pi) for pi in p]), np.broadcast_to(-R.T, (len(p), 3, 3))], 2)
    J = (Jp @ dp).reshape(-1, 6)
    cov6 = np.linalg.pinv(J.T @ J) * sig**2
    return PnPSolution(R, C, cov6, inl, sig)
