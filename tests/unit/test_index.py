from __future__ import annotations

import numpy as np

from velarya.index.vector_index import VectorIndex


def test_index_exact_search_recovers_self():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(50, 16)).astype(np.float32)
    idx = VectorIndex(16).build(emb)
    scores, ids = idx.search(emb[:5], k=1)
    assert ids[:, 0].tolist() == list(range(5))  # each vector's nearest is itself
    assert (scores[:, 0] > 0.99).all()
    assert len(idx) == 50


def test_index_custom_ids():
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(8, 4)).astype(np.float32)
    ids = np.array([10, 20, 30, 40, 50, 60, 70, 80])
    idx = VectorIndex(4).build(emb, ids)
    _, got = idx.search(emb[2:3], k=1)
    assert got[0, 0] == 30
