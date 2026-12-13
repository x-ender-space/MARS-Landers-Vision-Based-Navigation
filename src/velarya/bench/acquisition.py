"""Wide-prior acquisition (km-scale uncertainty): correlation vs FM-embedding retrieval.

Both methods get the *same* input: the live frame rectified onto a north-up ground grid centred on the
camera nadir (needs only attitude + AGL, both known from IMU/CK + altimeter), at a band-dependent scale.
  * correlation — masked FFT normalised cross-correlation of the rectified frame against the onboard
    ortho map over the prior window; peak = camera nadir position.
  * retrieval   — global embedding of the rectified frame vs a precomputed DB of ortho-tile embeddings
    (built on the ground, stored onboard); best tile centre = coarse position.
Both are followed by the same v3 pose-align refinement. Compute and storage are reported per method.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import map_coordinates, zoom
from scipy.signal import fftconvolve

from velarya.geometry.camera import PinholeCamera
from velarya.geometry.terrain import TerrainMap, TerrainPyramid
from velarya.head_a.features import lcn


def rectify_to_ground(image: np.ndarray, cam: PinholeCamera, R_wc: np.ndarray, agl: float, half_m: float,
                      n_px: int) -> tuple[np.ndarray, np.ndarray]:
    """North-up ground image (row 0 = north) of ±half_m around the camera nadir, flat-ground model."""
    g = (np.arange(n_px) - (n_px - 1) / 2) * (2 * half_m / n_px)
    E, N = np.meshgrid(g, -g)
    X = np.stack([E, N, np.full_like(E, -agl)], -1)  # relative to the camera centre
    p = X.reshape(-1, 3) @ R_wc  # == (R_wc.T @ X.T).T
    uv, ok = cam.project(p)
    ok &= cam.in_image(uv)
    out = map_coordinates(np.nan_to_num(image, nan=float(np.nanmean(image))), [uv[:, 1], uv[:, 0]], order=1,
                          mode="nearest")
    out = np.where(ok, out, np.nan).reshape(n_px, n_px)
    return out.astype(np.float32), ok.reshape(n_px, n_px)


def map_at_gsd(terrain: TerrainMap | TerrainPyramid, gsd: float) -> TerrainMap:
    """Whole-map ortho at (approximately) ``gsd`` — the onboard correlation map for one altitude band."""
    levels = terrain.levels if isinstance(terrain, TerrainPyramid) else [terrain]
    ext = max(levels, key=lambda t: t.shape[0] * t.gsd)  # largest extent
    f = max(1, int(round(gsd / ext.gsd)))
    return ext.downsample(f)


def masked_ncc(search: np.ndarray, search_valid: np.ndarray, tmpl: np.ndarray, tmask: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation of a masked template over a (masked) search image ('valid' mode)."""
    S = np.where(search_valid, search, 0.0).astype(np.float64)
    Sv = search_valid.astype(np.float64)
    M = tmask.astype(np.float64)
    T = np.where(tmask, tmpl, 0.0).astype(np.float64)
    nM = M.sum()
    T = (T - (T * M).sum() / nM) * M
    Tn = np.sqrt((T**2).sum()) + 1e-12
    fl = lambda a: a[::-1, ::-1]  # noqa: E731 - correlation via convolution with a flipped kernel
    A = fftconvolve(S, fl(T), mode="valid")
    B = fftconvolve(S, fl(M), mode="valid")
    C = fftconvolve(S * S, fl(M), mode="valid")
    V = fftconvolve(Sv, fl(M), mode="valid")
    var = np.maximum(C - B * B / nM, 1e-9)
    ncc = A / (Tn * np.sqrt(var))
    ncc[V < 0.95 * nM] = -1.0  # template falls off the mapped area
    return ncc


def correlation_flops(search_px: int, tmpl_px: int) -> float:
    n = search_px + tmpl_px
    return 4 * 3 * 5.0 * n * n * np.log2(max(n * n, 2))  # 4 correlations × (2 fwd + 1 inv FFT) × 5N log N


@dataclass
class TileDB:
    centers: np.ndarray  # (N,2) ENU tile centres (m)
    emb: np.ndarray  # (N,D) L2-normalised float16
    half_m: float
    stride_m: float
    build_s: float = 0.0
    pca_mean: np.ndarray | None = None
    pca_basis: np.ndarray | None = None  # (k,D)
    q_scale: float = 1.0
    emb_q: np.ndarray | None = None  # (N,k) int8 compressed

    def bytes_fp16(self) -> int:
        return int(self.emb.shape[0] * self.emb.shape[1] * 2 + self.centers.nbytes)

    def bytes_q(self) -> int:
        return 0 if self.emb_q is None else int(self.emb_q.nbytes + self.centers.nbytes)

    def compress(self, k: int = 128) -> None:
        X = self.emb.astype(np.float64)
        mu = X.mean(0)
        _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
        B = Vt[:k]
        Z = (X - mu) @ B.T
        self.q_scale = float(np.abs(Z).max() / 127.0 + 1e-12)
        self.pca_mean, self.pca_basis = mu.astype(np.float32), B.astype(np.float32)
        self.emb_q = np.clip(np.round(Z / self.q_scale), -127, 127).astype(np.int8)

    def query(self, e: np.ndarray, window: tuple[float, float, float, float], *, compressed: bool = False,
              k: int = 5) -> list[tuple[np.ndarray, float]]:
        x0, x1, y0, y1 = window
        sel = (self.centers[:, 0] >= x0) & (self.centers[:, 0] <= x1) & (self.centers[:, 1] >= y0) & (self.centers[:, 1] <= y1)
        idx = np.nonzero(sel)[0]
        if len(idx) == 0:
            return []
        if compressed:
            z = (e - self.pca_mean) @ self.pca_basis.T
            D = self.emb_q[idx].astype(np.float32) * self.q_scale
            s = D @ z / (np.linalg.norm(D, axis=1) * np.linalg.norm(z) + 1e-12)
        else:
            en = e / (np.linalg.norm(e) + 1e-12)
            s = self.emb[idx].astype(np.float32) @ en
        o = np.argsort(s)[::-1][:k]
        return [(self.centers[idx[i]], float(s[i])) for i in o]


def build_tile_db(omap: TerrainMap, embed_fn: Callable[[np.ndarray], np.ndarray], half_m: float, n_px: int,
                  stride_m: float, min_valid: float = 0.95) -> TileDB:
    import time

    t0 = time.time()
    H, W = omap.shape
    xs = np.arange(omap.x0 + half_m, omap.x0 + (W - 1) * omap.gsd - half_m, stride_m)
    ys = np.arange(omap.y0 - (H - 1) * omap.gsd + half_m, omap.y0 - half_m, stride_m)
    centers, embs = [], []
    hp = half_m / omap.gsd
    for cy in ys:
        for cx in xs:
            r, c = omap.world_to_rc(np.array(cx), np.array(cy))
            r0, r1, c0, c1 = int(r - hp), int(r + hp), int(c - hp), int(c + hp)
            tile = omap.ortho[r0:r1, c0:c1]
            if tile.size == 0 or np.isfinite(tile).mean() < min_valid:
                continue
            tile = zoom(np.nan_to_num(tile, nan=float(np.nanmean(tile))), n_px / tile.shape[0], order=1)
            embs.append(embed_fn(tile))
            centers.append((cx, cy))
    E = np.asarray(embs, np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
    return TileDB(np.asarray(centers), E.astype(np.float16), half_m, stride_m, time.time() - t0)


@dataclass
class CorrResult:
    xy: np.ndarray
    peak: float
    ratio: float  # best / second-best peak (outside the best's neighbourhood)
    flops: float
    extra: dict = field(default_factory=dict)


def correlate_window(omap: TerrainMap, rect: np.ndarray, rmask: np.ndarray, window, ncc_fn=masked_ncc
                     ) -> CorrResult | None:
    """Correlate the rectified frame over the map restricted to ``window`` (x0,x1,y0,y1 of nadir centres)."""
    n = rect.shape[0]
    g = omap.gsd
    x0, x1, y0, y1 = window
    half = n * g / 2
    r_top, c_left = omap.world_to_rc(np.array(x0 - half), np.array(y1 + half))
    r_bot, c_right = omap.world_to_rc(np.array(x1 + half), np.array(y0 - half))
    H, W = omap.shape
    r0, r1 = max(0, int(r_top)), min(H, int(np.ceil(r_bot)) + 1)
    c0, c1 = max(0, int(c_left)), min(W, int(np.ceil(c_right)) + 1)
    S = omap.ortho[r0:r1, c0:c1]
    if S.shape[0] <= n or S.shape[1] <= n:
        return None
    Sv = np.isfinite(S)
    Sl = lcn(np.where(Sv, S, np.nan), sigma=8.0)
    Tl = lcn(np.where(rmask, rect, np.nan), sigma=8.0)
    ncc = ncc_fn(Sl, Sv, Tl, rmask)
    i = int(np.argmax(ncc))
    rr, cc = np.unravel_index(i, ncc.shape)
    best = float(ncc[rr, cc])
    m = ncc.copy()
    rad = max(3, n // 8)
    m[max(0, rr - rad): rr + rad + 1, max(0, cc - rad): cc + rad + 1] = -1
    second = float(m.max())
    # template centre in map pixels
    rc_r = r0 + rr + (n - 1) / 2
    rc_c = c0 + cc + (n - 1) / 2
    x, y = omap.rc_to_world(np.array(rc_r), np.array(rc_c))
    return CorrResult(np.array([float(x), float(y)]), best, best / max(second, 1e-6),
                      correlation_flops(max(S.shape), n), {"search_px": S.shape})
