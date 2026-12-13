from __future__ import annotations

import numpy as np
import torch

from velarya.align.align_trainer import Stage2Trainer
from velarya.align.contrastive import HardNegativeMiner, info_nce
from velarya.align.descent_encoder import DescentEncoder
from velarya.fm.backbone import FMConfig
from velarya.fm.encoder_api import FMEncoder

torch.manual_seed(0)


def test_info_nce_low_when_positive_aligned():
    q = torch.randn(4, 16)
    pos = q.clone()  # perfect positive
    neg = torch.randn(4, 8, 16)
    loss_good = info_nce(q, pos, neg)
    loss_bad = info_nce(q, torch.randn(4, 16), neg)
    assert loss_good < loss_bad


def test_descent_encoder_shapes_and_film():
    cfg = FMConfig.nano()
    enc = DescentEncoder(cfg, film_on="gsd")
    frame = torch.randn(2, 1, 32, 32)
    out = enc(frame, gsd_m=1.5, altitude_m=900.0)
    n = enc.backbone.n_patches(32)
    assert out.dense_tokens.shape == (2, n, cfg.dim)
    assert out.pooled.shape[0] == 2


def test_hard_negative_miner_selects_annulus():
    centroids = np.array([[0, 0], [10, 0], [100, 0], [1000, 0]], float)
    miner = HardNegativeMiner(centroids, min_radius_m=5.0, max_radius_m=200.0)
    cand = miner.candidates(np.array([0.0, 0.0]))
    assert set(cand.tolist()) == {1, 2}  # 10 m and 100 m are in the annulus; 0 and 1000 out


def test_stage2_keeps_fm_frozen_and_trains():
    cfg = FMConfig.nano()
    fm = FMEncoder.from_config(cfg)
    descent = DescentEncoder(cfg)
    trainer = Stage2Trainer(fm, descent, lr=1e-2)

    frame = torch.randn(1, 1, 32, 32)
    pos_tile = torch.randn(1, 1, 32, 32)
    band_ids = torch.zeros(1, dtype=torch.long)
    neg = torch.randn(8, descent.agg(descent(frame, gsd_m=1.0, altitude_m=900.0).dense_tokens).shape[-1])

    loss = trainer.step(frame, 1.0, 900.0, pos_tile, band_ids, neg)
    assert np.isfinite(loss)
    # FM parameters never require grad
    assert all(not p.requires_grad for p in fm.parameters())
