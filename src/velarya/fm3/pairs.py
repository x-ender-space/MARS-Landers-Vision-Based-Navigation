"""Real descent↔map training pairs with dense ground-truth correspondences (FM v3, phase 1).

For a real frame with calibrated true pose:
  1. refine the pose by direct alignment at SPICE truth (tight priors) → (R̃, C̃); drop low-ZNCC frames,
  2. render the map at a perturbed pose (R', C') → reference image + per-pixel 3-D points X(u),
  3. project X(u) into the live camera at (R̃, C̃): u_ℓ = π(R̃ᵀ(X(u) − C̃)) → dense GT flow, from real
     imagery, with no annotation.
Images are resampled to S×S (default 512) so both the ViT and the fine CNN see a fixed grid; the GT
coordinates are scaled consistently (anisotropic scaling cancels because both images share it).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import zoom

from velarya.geometry.se3 import exp_so3
from velarya.geometry.terrain import render_view
from velarya.head_a.pose_align import PoseAlignConfig, PosePrior, align_pose
from velarya.runtime.vision import _crop_for_view


@dataclass
class PairSpec:
    size: int = 512
    pos_frac: float = 0.10  # δC 1σ as a fraction of the footprint half-width
    rot_deg: float = 1.0
    n_per_frame: int = 4
    stride: int = 4  # GT sampled on the reference grid every `stride` px (in S×S coords)
    min_zncc: float = -1.0  # real-vs-map ZNCC is inherently low (0.02–0.15 on LCAM); rely on calibrated geometry
    refine: bool = True


def _resize(a: np.ndarray, S: int) -> np.ndarray:
    a = np.nan_to_num(a, nan=float(np.nanmean(a)) if np.isfinite(a).any() else 0.0)
    return zoom(a, (S / a.shape[0], S / a.shape[1]), order=1)[:S, :S].astype(np.float32)


def refine_pose(live, cam, terrain, R, C):
    sub = _crop_for_view(terrain, cam, R, C, 0.0)
    if sub is None:
        return None
    ref = render_view(sub, cam, R, C)
    if ref.coverage < 0.6:
        return None
    pr = PosePrior(R, C, np.full(3, np.radians(1.0)), np.diag([2.0**2, 2.0**2, 2.0**2]))
    res = align_pose(live, ref, pr, cfg=PoseAlignConfig(search=False, levels=(4, 2, 1)))
    return res


def make_pairs(seq, calib, frame_idx, spec: PairSpec | None = None, seed: int = 0):
    """Yield dicts: live (S,S), ref (S,S), uv_ref (N,2), uv_live (N,2) in S×S pixel coords, meta."""
    spec = spec or PairSpec()
    cam = seq.camera
    rng = np.random.default_rng(seed)
    sx, sy = spec.size / cam.width, spec.size / cam.height
    for i in frame_idx:
        f = seq.frames[i]
        R = calib.attitude(f.R_wc_nav)
        live = calib.image(f.image, cam)
        C, zn = f.C_true, float("nan")
        if spec.refine:
            res = refine_pose(live, cam, seq.terrain, R, C)
            if res is None or res.zncc < spec.min_zncc:
                continue
            R, C, zn = res.R_wc, res.C, res.zncc
        gz = float(seq.terrain.height(np.array(C[0]), np.array(C[1])))
        foot = (C[2] - gz) * (cam.cx + 0.5) / cam.fx
        for k in range(spec.n_per_frame):
            dC = np.r_[rng.normal(0, spec.pos_frac * foot, 2), rng.normal(0, 0.02 * (C[2] - gz))]
            Rp = R @ exp_so3(rng.normal(0, np.radians(spec.rot_deg), 3))
            Cp = C + dC
            sub = _crop_for_view(seq.terrain, cam, Rp, Cp, 0.0)
            if sub is None:
                continue
            ref = render_view(sub, cam, Rp, Cp)
            if ref.coverage < 0.7:
                continue
            # GT: reference grid (in native camera px) -> 3-D point -> live pixel at the refined true pose
            g = np.arange(spec.stride / 2, spec.size, spec.stride)
            gu, gv = np.meshgrid(g / sx, g / sy)  # native coords of the S×S grid samples
            rc = np.clip(np.round(np.stack([gu, gv], -1)).astype(int), 0, [cam.width - 1, cam.height - 1])
            valid = ref.valid[rc[..., 1], rc[..., 0]]
            X = ref.points[rc[..., 1], rc[..., 0]][valid]
            uv_l, front = cam.project((X - C) @ R)
            ok = front & cam.in_image(uv_l, 2.0)
            uv_r = np.stack([gu, gv], -1)[valid][ok]
            uv_l = uv_l[ok]
            if len(uv_r) < 500:
                continue
            yield {
                "live": _resize(live, spec.size).astype(np.float16),
                "ref": _resize(ref.image, spec.size).astype(np.float16),
                "uv_ref": (uv_r * [sx, sy]).astype(np.float32),
                "uv_live": (uv_l * [sx, sy]).astype(np.float32),
                "frame": i, "agl": float(f.agl), "zncc": zn, "k": k,
            }
