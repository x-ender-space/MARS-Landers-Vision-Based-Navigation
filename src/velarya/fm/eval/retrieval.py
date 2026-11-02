"""Frozen-kNN retrieval recall (place-recognition proxy).

Uses faiss when available (Spark), else a numpy cosine fallback (laptop). Query and gallery
embeddings are matched by a shared class/place label; recall@k counts a hit if any of the k
nearest gallery items shares the query's label.
"""

from __future__ import annotations

import numpy as np


def _l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def _knn_cosine(query: np.ndarray, gallery: np.ndarray, k: int) -> np.ndarray:
    """Return indices (Q, k) of the top-k gallery items per query by cosine similarity."""
    try:  # faiss path (Spark)
        import faiss  # type: ignore

        g = _l2norm(gallery).astype(np.float32)
        q = _l2norm(query).astype(np.float32)
        index = faiss.IndexFlatIP(g.shape[1])
        index.add(g)
        _, idx = index.search(q, k)
        return idx
    except Exception:  # numpy fallback (laptop)
        g = _l2norm(gallery.astype(np.float64))
        q = _l2norm(query.astype(np.float64))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            sims = q @ g.T  # (Q, G)
        return np.argsort(-sims, axis=1)[:, :k]


def recall_at_k(
    query: np.ndarray,
    query_labels: np.ndarray,
    gallery: np.ndarray,
    gallery_labels: np.ndarray,
    k: int = 5,
) -> float:
    idx = _knn_cosine(query, gallery, k)
    retrieved = gallery_labels[idx]  # (Q, k)
    hits = (retrieved == query_labels[:, None]).any(axis=1)
    return float(hits.mean())


def frozen_knn_recall(
    embeddings: np.ndarray,
    labels: np.ndarray,
    train_ids: list[int],
    val_ids: list[int],
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[int, float]:
    """Recall@k querying val embeddings against the train gallery (geographic-holdout)."""
    g, gl = embeddings[train_ids], labels[train_ids]
    q, ql = embeddings[val_ids], labels[val_ids]
    return {k: recall_at_k(q, ql, g, gl, k=k) for k in ks}
