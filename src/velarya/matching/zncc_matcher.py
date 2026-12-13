"""Dependency-free baseline matcher: corners in the live frame, local ZNCC search in the reference.

Runs anywhere (laptop tests) and is the floor the learned matchers must beat. Assumes the reference is
rendered near the true pose (search radius ≈ prior error in pixels), which is exactly the TRN setting.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from velarya.head_a.features import lcn_features
from velarya.matching.base import Matches, register


def harris(img: np.ndarray, sigma: float = 1.5, k: float = 0.05) -> np.ndarray:
    gy, gx = np.gradient(img)
    a = gaussian_filter(gx * gx, sigma)
    b = gaussian_filter(gy * gy, sigma)
    c = gaussian_filter(gx * gy, sigma)
    return a * b - c * c - k * (a + b) ** 2


class ZNCCMatcher:
    name = "zncc"

    def __init__(self, n_corners: int = 400, patch: int = 11, search: int = 24, min_zncc: float = 0.5,
                 ratio: float = 0.95):
        self.n_corners = n_corners
        self.patch = patch
        self.search = search
        self.min_zncc = min_zncc
        self.ratio = ratio

    def match(self, live: np.ndarray, ref: np.ndarray, ref_valid: np.ndarray | None = None) -> Matches:
        L = lcn_features(live)[0]
        Rf = lcn_features(np.where(ref_valid, ref, np.nan) if ref_valid is not None else ref)[0]
        h, w = L.shape
        r = self.patch // 2
        m = self.search + r + 1
        resp = harris(L)
        peaks = (resp == maximum_filter(resp, size=9)) & (resp > 0)
        peaks[:m] = peaks[-m:] = False
        peaks[:, :m] = peaks[:, -m:] = False
        ys, xs = np.nonzero(peaks)
        order = np.argsort(resp[ys, xs])[::-1][: self.n_corners]
        ys, xs = ys[order], xs[order]
        uv_l, uv_r, sc = [], [], []
        for y, x in zip(ys, xs, strict=False):
            p = L[y - r : y + r + 1, x - r : x + r + 1]
            p = (p - p.mean()) / (p.std() + 1e-6)
            win = Rf[y - self.search - r : y + self.search + r + 1, x - self.search - r : x + self.search + r + 1]
            if ref_valid is not None and not ref_valid[y - self.search : y + self.search + 1,
                                                       x - self.search : x + self.search + 1].all():
                continue
            # sliding ZNCC via FFT-free stride tricks (windows are small)
            from numpy.lib.stride_tricks import sliding_window_view

            sw = sliding_window_view(win, (self.patch, self.patch))
            mu = sw.mean((-1, -2), keepdims=True)
            sd = sw.std((-1, -2), keepdims=True) + 1e-6
            z = (((sw - mu) / sd) * p).mean((-1, -2))
            i = int(np.argmax(z))
            zi = z.ravel()[i]
            if zi < self.min_zncc:
                continue
            dy, dx = np.unravel_index(i, z.shape)
            # ratio test against the best response outside a 3px neighbourhood
            zz = z.copy()
            zz[max(0, dy - 3) : dy + 4, max(0, dx - 3) : dx + 4] = -1
            if zz.max() > self.ratio * zi:
                continue
            # sub-pixel parabola
            def par(a, b, c):
                d = a - 2 * b + c
                return 0.5 * (a - c) / d if abs(d) > 1e-9 else 0.0

            sx = par(z[dy, dx - 1], zi, z[dy, dx + 1]) if 0 < dx < z.shape[1] - 1 else 0.0
            sy = par(z[dy - 1, dx], zi, z[dy + 1, dx]) if 0 < dy < z.shape[0] - 1 else 0.0
            uv_l.append((x, y))
            uv_r.append((x - self.search + dx + sx, y - self.search + dy + sy))
            sc.append(zi)
        if not uv_l:
            e = np.zeros((0, 2))
            return Matches(e, e, np.zeros(0))
        return Matches(np.asarray(uv_l, float), np.asarray(uv_r, float), np.asarray(sc, float))


@register("zncc")
def _zncc(**kw) -> ZNCCMatcher:
    return ZNCCMatcher(**kw)
