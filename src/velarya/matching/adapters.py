"""Adapters for off-the-shelf matchers (zero-shot baselines, plan P3).

All imports are lazy: the factories raise ImportError where the package/weights are absent (laptop),
and ``available_matchers()`` reports that instead of failing. Images are float grayscale (H,W); each
adapter normalises to what its network expects. Weights download on first use — DGX only.
"""

from __future__ import annotations

import numpy as np

from velarya.matching.base import Matches, register


def _to_unit(img: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    a = np.asarray(img, np.float32)
    m = np.isfinite(a) if valid is None else (valid & np.isfinite(a))
    if not m.any():
        return np.zeros_like(a)
    lo, hi = np.percentile(a[m], [1, 99])
    out = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    out[~m] = 0.0
    return out


def _filter_valid(uv_ref: np.ndarray, valid: np.ndarray | None) -> np.ndarray:
    if valid is None or len(uv_ref) == 0:
        return np.ones(len(uv_ref), bool)
    rc = np.clip(np.round(uv_ref).astype(int), 0, [valid.shape[1] - 1, valid.shape[0] - 1])
    return valid[rc[:, 1], rc[:, 0]]


class SIFTMatcher:
    """OpenCV SIFT + Lowe ratio — the classical descriptor baseline."""

    name = "sift"

    def __init__(self, ratio: float = 0.8, nfeatures: int = 4000):
        import cv2

        self.cv2 = cv2
        self.sift = cv2.SIFT_create(nfeatures=nfeatures)
        self.ratio = ratio

    def match(self, live, ref, ref_valid=None) -> Matches:
        cv2 = self.cv2
        a = (_to_unit(live) * 255).astype(np.uint8)
        b = (_to_unit(ref, ref_valid) * 255).astype(np.uint8)
        mask_b = None if ref_valid is None else (ref_valid.astype(np.uint8) * 255)
        ka, da = self.sift.detectAndCompute(a, None)
        kb, db = self.sift.detectAndCompute(b, mask_b)
        if da is None or db is None or len(ka) < 2 or len(kb) < 2:
            e = np.zeros((0, 2))
            return Matches(e, e, np.zeros(0))
        knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
        good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < self.ratio * n.distance]
        ua = np.array([ka[m.queryIdx].pt for m in good], float).reshape(-1, 2)
        ub = np.array([kb[m.trainIdx].pt for m in good], float).reshape(-1, 2)
        sc = np.array([1.0 / (1.0 + m.distance) for m in good], float)
        return Matches(ua, ub, sc)


class _TorchMatcher:
    def __init__(self, device: str | None = None):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _t(self, img):
        return self.torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))[None, None].to(self.device)


class LoFTRMatcher(_TorchMatcher):
    """kornia LoFTR (outdoor weights) — detector-free dense matching."""

    name = "loftr"

    def __init__(self, device: str | None = None, min_conf: float = 0.3, ckpt: str | None = None):
        super().__init__(device)
        import kornia.feature as KF

        self.net = KF.LoFTR(pretrained="outdoor")
        if ckpt:  # Mars fine-tuned weights (coarse transformer), see scripts/v2/train_loftr_mars.py
            self.net.load_state_dict(self.torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
            self.name = "loftr_mars"
        self.net = self.net.to(self.device).eval()
        self.min_conf = min_conf

    def match(self, live, ref, ref_valid=None) -> Matches:
        with self.torch.no_grad():
            out = self.net({"image0": self._t(_to_unit(live)), "image1": self._t(_to_unit(ref, ref_valid))})
        ua = out["keypoints0"].cpu().numpy()
        ub = out["keypoints1"].cpu().numpy()
        sc = out["confidence"].cpu().numpy()
        keep = (sc >= self.min_conf) & _filter_valid(ub, ref_valid)
        return Matches(ua[keep], ub[keep], sc[keep])


class LightGlueMatcher(_TorchMatcher):
    """kornia DISK features + LightGlue."""

    name = "lightglue"

    def __init__(self, device: str | None = None, max_kpts: int = 2048):
        super().__init__(device)
        import kornia.feature as KF

        self.KF = KF
        self.disk = KF.DISK.from_pretrained("depth").to(self.device).eval()
        self.lg = KF.LightGlueMatcher("disk").to(self.device).eval()
        self.max_kpts = max_kpts

    def match(self, live, ref, ref_valid=None) -> Matches:
        torch = self.torch
        KF = self.KF
        imgs = [_to_unit(live), _to_unit(ref, ref_valid)]
        with torch.no_grad():
            feats = []
            for im in imgs:
                t = self._t(im).repeat(1, 3, 1, 1)
                h, w = im.shape
                pad = lambda x: (x + 15) // 16 * 16  # noqa: E731 - DISK needs /16
                tp = torch.nn.functional.pad(t, (0, pad(w) - w, 0, pad(h) - h))
                f = self.disk(tp, self.max_kpts, pad_if_not_divisible=True)[0]
                feats.append((f, (h, w)))
            (f0, s0), (f1, s1) = feats
            lafs0 = KF.laf_from_center_scale_ori(f0.keypoints[None], torch.full((1, len(f0.keypoints), 1, 1), 10.0, device=self.device))
            lafs1 = KF.laf_from_center_scale_ori(f1.keypoints[None], torch.full((1, len(f1.keypoints), 1, 1), 10.0, device=self.device))
            hw0 = torch.tensor(s0, device=self.device)
            hw1 = torch.tensor(s1, device=self.device)
            dists, idx = self.lg(f0.descriptors, f1.descriptors, lafs0, lafs1, hw1=hw0, hw2=hw1)
        idx = idx.cpu().numpy()
        ua = f0.keypoints.cpu().numpy()[idx[:, 0]]
        ub = f1.keypoints.cpu().numpy()[idx[:, 1]]
        sc = 1.0 - dists.cpu().numpy().ravel()
        keep = _filter_valid(ub, ref_valid)
        return Matches(ua[keep], ub[keep], sc[keep])


class RoMaMatcher(_TorchMatcher):
    """RoMa (romatch) dense warp matcher — strongest published zero-shot cross-domain matcher."""

    name = "roma"

    def __init__(self, device: str | None = None, n_samples: int = 2000):
        super().__init__(device)
        from romatch import roma_outdoor

        self.model = roma_outdoor(device=self.device)
        for mod in self.model.modules():  # use romatch's native-torch local correlation (no CUDA ext build)
            if hasattr(mod, "use_custom_corr"):
                mod.use_custom_corr = False
        self.n = n_samples

    def match(self, live, ref, ref_valid=None) -> Matches:
        from PIL import Image

        a = Image.fromarray((_to_unit(live) * 255).astype(np.uint8)).convert("RGB")
        b = Image.fromarray((_to_unit(ref, ref_valid) * 255).astype(np.uint8)).convert("RGB")
        warp, cert = self.model.match(a, b, device=self.device)
        m, c = self.model.sample(warp, cert, num=self.n)
        h0, w0 = live.shape
        h1, w1 = ref.shape
        ka, kb = self.model.to_pixel_coordinates(m, h0, w0, h1, w1)
        ua, ub, sc = ka.cpu().numpy(), kb.cpu().numpy(), c.cpu().numpy()
        keep = _filter_valid(ub, ref_valid)
        return Matches(ua[keep], ub[keep], sc[keep])


register("sift")(lambda **kw: SIFTMatcher(**kw))
register("loftr")(lambda **kw: LoFTRMatcher(**kw))
register("lightglue")(lambda **kw: LightGlueMatcher(**kw))
register("roma")(lambda **kw: RoMaMatcher(**kw))


class FM3Matcher(_TorchMatcher):
    """FM v3 dense matcher (frozen Mars-FM tokens + trained coarse/fine heads). Checkpoint from
    ``ckpt`` or $VELARYA_FM3_CKPT."""

    name = "fm3"

    def __init__(self, ckpt: str | None = None, device: str | None = None, thr: float = 0.05):
        super().__init__(device)
        import os

        from velarya.fm.dense import FrozenViT
        from velarya.fm3.model import DenseMatcherV3

        path = ckpt or os.environ["VELARYA_FM3_CKPT"]
        ck = self.torch.load(path, map_location="cpu", weights_only=False)
        self.model = DenseMatcherV3().to(self.device).eval()
        self.model.load_state_dict(ck["model"])
        self.vit = FrozenViT.load(ck.get("backbone", "rc"), self.device)
        self.thr = thr

    def match(self, live, ref, ref_valid=None) -> Matches:
        from scipy.ndimage import zoom

        from velarya.fm3.model import G, S, match
        from velarya.fm3.train_utils import norm_img

        h0, w0 = live.shape
        h1, w1 = ref.shape
        L = zoom(np.nan_to_num(live, nan=float(np.nanmean(live))), (S / h0, S / w0), order=1)[:S, :S]
        Rr = zoom(np.nan_to_num(ref, nan=0.0), (S / h1, S / w1), order=1)[:S, :S]
        rv = None
        if ref_valid is not None:
            rvz = zoom(ref_valid.astype(np.float32), (G / h1, G / w1), order=1)[:G, :G] > 0.9
            rv = rvz
        t = self.torch
        tl = t.from_numpy(self.vit._tokens(L).reshape(G, G, -1))[None].to(self.device)
        tr = t.from_numpy(self.vit._tokens(Rr).reshape(G, G, -1))[None].to(self.device)
        il = t.from_numpy(norm_img(L))[None, None].to(self.device)
        ir = t.from_numpy(norm_img(Rr))[None, None].to(self.device)
        ul, ur, cf = match(self.model, tl, il, tr, ir, ref_valid=rv, thr=self.thr)
        ul = ul * [w0 / S, h0 / S]
        ur = ur * [w1 / S, h1 / S]
        return Matches(ul, ur, cf)


register("fm3")(lambda **kw: FM3Matcher(**kw))
