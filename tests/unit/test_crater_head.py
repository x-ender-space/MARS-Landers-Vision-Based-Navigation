"""Learned crater head on dense tokens: heatmap primitives + it learns to read craters from features."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from velarya.head_b.crater_head import (
    CraterHead,
    FineFuseCraterHead,
    PhaseAwareCraterDetector,
    detect_from_heatmap,
    heatmap_target,
)


def test_phase_aware_detector_switches_by_altitude():
    """Router uses LoG at/above the switch altitude and the fine head below it."""
    det = PhaseAwareCraterDetector(
        switch_alt_m=300.0,
        log_detect=lambda w: [("LOG_HIT", 1.0)],
        fine_detect=lambda w: [("FINE_HIT", 1.0)],
    )
    assert det.mode_for(2000.0) == "LoG"
    assert det.mode_for(300.0) == "LoG"       # boundary is coarse-inclusive
    assert det.mode_for(120.0) == "fine"
    out_hi, mode_hi = det(None, 2000.0)
    out_lo, mode_lo = det(None, 120.0)
    assert mode_hi == "LoG" and out_hi[0][0] == "LOG_HIT"
    assert mode_lo == "fine" and out_lo[0][0] == "FINE_HIT"


def test_heatmap_target_and_detect_roundtrip():
    grid, stride = 37, 6.0
    craters = [(60.0, 30.0), (120.0, 180.0)]
    H = heatmap_target(craters, grid, stride, sigma=1.0)
    uv, _ = detect_from_heatmap(H, stride, threshold=0.5)
    for cu, cv in craters:
        d = np.min(np.linalg.norm(uv - np.array([cu, cv]), axis=1)) if len(uv) else 1e9
        assert d < stride * 1.5  # recovered a peak near each input crater


def test_crater_head_learns_to_detect_from_features():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    grid, C, B, stride = 24, 64, 16, 4.0

    def make():
        craters = [(rng.uniform(0, grid * stride), rng.uniform(0, grid * stride))
                   for _ in range(int(rng.integers(2, 6)))]
        H = heatmap_target(craters, grid, stride_px=stride, sigma=1.2)
        feat = rng.standard_normal((grid, grid, C)).astype(np.float32)
        feat[..., 0] = 3.0 * H + 0.3 * feat[..., 0]  # crater signal is carried in the features
        return feat, H

    data = [make() for _ in range(B)]
    X = torch.tensor(np.stack([d[0] for d in data]))
    Y = torch.tensor(np.stack([d[1] for d in data]))

    head = CraterHead(in_dim=C, hidden=64)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    l0 = None
    for it in range(300):
        opt.zero_grad()
        loss = loss_fn(head(X), Y)
        loss.backward()
        opt.step()
        if it == 0:
            l0 = float(loss.detach())
    assert float(loss.detach()) < 0.5 * l0  # the head learns to read crater structure from features

    # detection recall on a fresh sample
    fe, Ht = make()
    pred = torch.sigmoid(head(torch.tensor(fe[None])))[0].detach().numpy()
    uv_p, _ = detect_from_heatmap(pred, stride, threshold=0.4)
    uv_t, _ = detect_from_heatmap(Ht, stride, threshold=0.5)
    hits = sum(
        1 for t in uv_t if len(uv_p) and np.min(np.linalg.norm(uv_p - t, axis=1)) < 2 * stride
    )
    assert hits >= max(1, int(0.6 * len(uv_t)))  # most true craters detected


def test_fine_fuse_head_shape_and_fine_localization():
    """FineFuseCraterHead decodes to a fine grid and localises a crater tighter than the token grid."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    C, tok, img_px, gfine = 64, 16, 128, 64
    stride_tok = img_px / tok          # coarse token-grid stride (8 px)
    stride_fine = img_px / gfine       # fine decode stride (2 px)

    def make():
        # one crater at a random sub-pixel location; signal is in the raw image (high-freq),
        # only weakly in the coarse tokens -> forces the head to use the image stem for precision.
        cu, cv = rng.uniform(20, img_px - 20), rng.uniform(20, img_px - 20)
        yy, xx = np.mgrid[0:img_px, 0:img_px]
        img = np.exp(-((xx - cu) ** 2 + (yy - cv) ** 2) / (2 * 3.0**2)).astype(np.float32)
        feat = 0.2 * rng.standard_normal((tok, tok, C)).astype(np.float32)
        H = heatmap_target([(cu, cv)], gfine, stride_px=stride_fine, sigma=1.5)
        return feat, img, H, (cu, cv)

    B = 24
    data = [make() for _ in range(B)]
    X = torch.tensor(np.stack([d[0] for d in data]))
    IM = torch.tensor(np.stack([d[1] for d in data]))[:, None]
    Y = torch.tensor(np.stack([d[2] for d in data]))

    head = FineFuseCraterHead(in_dim=C, gfine=gfine)
    assert head(X, IM).shape == (B, gfine, gfine)  # decodes to the fine grid

    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(250):
        opt.zero_grad()
        loss_fn(head(X, IM), Y).backward()
        opt.step()

    fe, im, _, (cu, cv) = make()
    pred = torch.sigmoid(head(torch.tensor(fe[None]), torch.tensor(im[None, None])))[0]
    uv, _ = detect_from_heatmap(pred.detach().numpy(), stride_fine, threshold=0.3)
    assert len(uv) >= 1
    d = np.min(np.linalg.norm(uv - np.array([cu, cv]), axis=1))
    # localised tighter than a whole coarse token cell -> the fine grid genuinely helps
    assert d < stride_tok
