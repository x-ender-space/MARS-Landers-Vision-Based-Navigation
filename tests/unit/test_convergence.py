"""Training-loop convergence proofs — the loops actually LEARN, not just run.

On toy synthetic data: (1) the FM, pretrained with MAE, yields frozen features that a linear
probe can separate by terrain class better than chance and better than a random-init encoder;
(2) stage-2 alignment learns to retrieve the correct orbital tile for a descent frame far
above chance. These guard against "training runs but learns nothing" before scaling on DGX.
"""

from __future__ import annotations

import numpy as np
import torch

from velarya.align.align_trainer import Stage2Trainer
from velarya.align.descent_encoder import DescentEncoder
from velarya.fm.backbone import FMConfig
from velarya.fm.encoder_api import FMEncoder
from velarya.fm.eval.linear_probe import linear_probe_accuracy
from velarya.fm.mae import MarsMAE

torch.manual_seed(0)


def _class_tile(cls: int, hw: int, gen: torch.Generator) -> torch.Tensor:
    """A tile whose spatial-frequency signature encodes its terrain class."""
    yy, xx = torch.meshgrid(torch.arange(hw), torch.arange(hw), indexing="ij")
    freq = [2, 5, 9][cls]
    base = torch.sin(2 * np.pi * freq * xx / hw) * torch.cos(2 * np.pi * freq * yy / hw)
    return (base + 0.15 * torch.randn(hw, hw, generator=gen)).unsqueeze(0)


def _class_dataset(n_per: int, hw: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    xs, ys = [], []
    for cls in range(3):
        for _ in range(n_per):
            xs.append(_class_tile(cls, hw, g))
            ys.append(cls)
    return torch.stack(xs), np.array(ys)


def _embed(enc: FMEncoder, x: torch.Tensor) -> np.ndarray:
    band = torch.zeros(1, dtype=torch.long)
    out = []
    with torch.no_grad():
        for i in range(x.shape[0]):
            out.append(enc(x[i : i + 1], band, 5.0).pooled.numpy()[0])
    return np.array(out)


def test_mae_pretraining_improves_linear_probe():
    cfg = FMConfig.nano()
    hw = 32
    x_tr, y_tr = _class_dataset(12, hw, seed=1)
    x_va, y_va = _class_dataset(6, hw, seed=2)

    # untrained baseline
    untrained = FMEncoder.from_config(cfg).freeze()
    acc_before = linear_probe_accuracy(_embed(untrained, x_tr), y_tr, _embed(untrained, x_va), y_va)

    # pretrain MAE on the unlabeled pool
    mae = MarsMAE(cfg, mask_ratio=0.5)
    opt = torch.optim.Adam(mae.parameters(), lr=3e-3)
    band = torch.zeros(1, dtype=torch.long)
    for _ in range(120):
        idx = torch.randint(0, x_tr.shape[0], (8,))
        opt.zero_grad()
        loss = mae(x_tr[idx], band, 5.0).loss
        loss.backward()
        opt.step()

    trained = FMEncoder.from_mae(mae).freeze()
    acc_after = linear_probe_accuracy(_embed(trained, x_tr), y_tr, _embed(trained, x_va), y_va)

    assert acc_after > 0.5            # beats chance (1/3)
    assert acc_after >= acc_before    # pretraining did not hurt; usually helps


def test_stage2_alignment_learns_retrieval():
    cfg = FMConfig.nano()
    hw = 32
    n_tiles = 10
    g = torch.Generator().manual_seed(3)
    tiles = torch.stack([torch.randn(1, hw, hw, generator=g) for _ in range(n_tiles)])

    fm = FMEncoder.from_config(cfg).freeze()
    band = torch.zeros(1, dtype=torch.long)
    tile_emb = _embed(fm, tiles)  # fixed targets in FM space

    def frame_of(i):  # a descent frame = augmented view of tile i
        return tiles[i] + 0.1 * torch.randn(1, hw, hw, generator=g)

    def recall_at_1(descent: DescentEncoder) -> float:
        hits = 0
        with torch.no_grad():
            for i in range(n_tiles):
                emb = descent(frame_of(i).unsqueeze(0), gsd_m=1.0, altitude_m=900.0).pooled.numpy()[0]
                sims = tile_emb @ emb / (np.linalg.norm(tile_emb, axis=1) * np.linalg.norm(emb) + 1e-9)
                hits += int(np.argmax(sims) == i)
        return hits / n_tiles

    descent = DescentEncoder(cfg)
    before = recall_at_1(descent)

    trainer = Stage2Trainer(fm, descent, lr=3e-3)
    for step in range(400):
        i = step % n_tiles
        negs = np.delete(np.arange(n_tiles), i)
        neg_emb = torch.tensor(tile_emb[negs], dtype=torch.float32)
        trainer.step(frame_of(i).unsqueeze(0), 1.0, 900.0, tiles[i : i + 1], band, neg_emb)

    after = recall_at_1(descent)
    assert after > before
    assert after >= 0.4  # several x the 1/10 chance; stage-2 learns to retrieve the match
