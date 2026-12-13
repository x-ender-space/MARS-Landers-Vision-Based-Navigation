from __future__ import annotations

import numpy as np
import torch

from velarya.common import testing as T
from velarya.fm.aggregation import GeM, NetVLAD
from velarya.fm.aux_heads import AuxHeads
from velarya.fm.backbone import FMConfig, MarsViT
from velarya.fm.encoder_api import FMEncoder
from velarya.fm.eval.linear_probe import linear_probe_accuracy
from velarya.fm.eval.retrieval import frozen_knn_recall, recall_at_k
from velarya.fm.mae import MarsMAE
from velarya.fm.patch_embed import CrossBandFusion, meta_token
from velarya.fm.warmstart import remap_to_mars, warm_start

torch.manual_seed(0)


def _batch(bands=1, hw=32, bs=2):
    x = torch.randn(bs, bands, hw, hw)
    band_ids = torch.arange(bands)
    return x, band_ids


def test_backbone_forward_shapes_single_and_multiband():
    cfg = FMConfig.nano()
    vit = MarsViT(cfg)
    for bands in (1, 3):
        x, bid = _batch(bands=bands, hw=32, bs=2)
        out = vit(x, bid, gsd_m=5.0)
        n = vit.n_patches(32)
        assert out.dense_tokens.shape == (2, n, cfg.dim)
        assert out.register_tokens.shape == (2, cfg.n_register, cfg.dim)


def test_crossband_c1_is_passthrough():
    fuse = CrossBandFusion(dim=8, heads=2)
    band_tokens = torch.randn(2, 1, 5, 8)
    out = fuse(band_tokens)
    assert torch.allclose(out, band_tokens[:, 0])


def test_meta_token_length_matches_dim():
    for d in (8, 32, 33):
        assert meta_token(2.5, dim=d).shape == (d,)


def test_gem_and_netvlad_shapes_and_norm():
    tokens = torch.randn(2, 16, 8)
    g = GeM()(tokens)
    assert g.shape == (2, 8)
    assert torch.allclose(g.norm(dim=-1), torch.ones(2), atol=1e-5)
    v = NetVLAD(num_clusters=4, dim=8)(tokens)
    assert v.shape == (2, 4 * 8)


def test_mae_loss_decreases_on_overfit():
    cfg = FMConfig.nano()
    mae = MarsMAE(cfg, mask_ratio=0.5)
    x, bid = _batch(bands=2, hw=32, bs=2)
    opt = torch.optim.Adam(mae.parameters(), lr=1e-2)
    first = None
    last = None
    for i in range(40):
        opt.zero_grad()
        out = mae(x, bid, gsd_m=5.0)
        out.loss.backward()
        opt.step()
        if i == 0:
            first = out.loss.item()
        last = out.loss.item()
    assert last < first  # the autoencoder actually learns the tiny batch


def test_aux_heads_masked_loss_is_finite_when_empty():
    head = AuxHeads(dim=8, n_mineral_classes=4)
    feat = torch.randn(3, 8)
    ti_t = torch.randn(3)
    min_t = torch.randint(0, 4, (3,))
    no_mask = torch.zeros(3, dtype=torch.bool)
    l_ti, l_min = head.loss(feat, ti_t, no_mask, min_t, no_mask)
    assert torch.isfinite(l_ti) and torch.isfinite(l_min)
    # with a label present, gradient flows
    some = torch.tensor([True, False, False])
    l_ti2, _ = head.loss(feat, ti_t, some, min_t, no_mask)
    l_ti2.backward()
    assert head.ti[0].weight.grad is not None


def test_frozen_encoder_blocks_grads():
    cfg = FMConfig.nano()
    enc = FMEncoder.from_config(cfg).freeze()
    assert enc.is_frozen
    assert all(not p.requires_grad for p in enc.parameters())
    tile = T.synthetic_tile(bands=1, hw=32, seed=1)
    emb = enc.encode_tile(tile)
    assert emb.dense_tokens.requires_grad is False


def test_warmstart_reinitializes_mars_specific_layers():
    cfg = FMConfig.nano()
    vit = MarsViT(cfg)
    # a "compatible Earth FM": copy current encoder weights, perturbed
    earth_sd = {k: v + 0.0 for k, v in vit.state_dict().items()}
    reinit = warm_start(vit, loader=lambda: earth_sd)
    # band_embed / fuse / register must be in the reinit list (not copied from Earth)
    assert any(k.startswith("embed.band_embed") for k in reinit)
    assert any(k.startswith("register") for k in reinit)


def test_remap_drops_shape_mismatches():
    cfg = FMConfig.nano()
    vit = MarsViT(cfg)
    earth_sd = {"encoder.layers.0.linear1.weight": torch.zeros(3, 3)}  # wrong shape
    loadable, reinit = remap_to_mars(earth_sd, vit)
    assert "encoder.layers.0.linear1.weight" not in loadable


def test_retrieval_recall_perfect_when_duplicated():
    # gallery == query labels duplicated -> recall@1 should be 1.0
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(20, 8))
    labels = np.arange(20) % 5
    embeddings = np.concatenate([emb, emb], axis=0)
    all_labels = np.concatenate([labels, labels])
    train_ids = list(range(20))
    val_ids = list(range(20, 40))
    rec = frozen_knn_recall(embeddings, all_labels, train_ids, val_ids, ks=(1, 5))
    assert rec[1] == 1.0


def test_recall_at_k_random_is_low():
    rng = np.random.default_rng(1)
    q = rng.normal(size=(50, 16))
    g = rng.normal(size=(200, 16))
    ql = rng.integers(0, 20, size=50)
    gl = rng.integers(0, 20, size=200)
    r = recall_at_k(q, ql, g, gl, k=1)
    assert 0.0 <= r <= 0.3  # ~1/20 chance, well below a real signal


def test_linear_probe_separates_two_gaussians():
    rng = np.random.default_rng(2)
    a = rng.normal(loc=-2.0, size=(100, 4))
    b = rng.normal(loc=2.0, size=(100, 4))
    x = np.concatenate([a, b])
    y = np.array([0] * 100 + [1] * 100)
    idx = rng.permutation(200)
    tr, va = idx[:150], idx[150:]
    acc = linear_probe_accuracy(x[tr], y[tr], x[va], y[va], epochs=200)
    assert acc > 0.9
