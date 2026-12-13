"""VectorIndex — exact cosine search with a faiss backend + numpy fallback.

The precision phase uses exact search on the gated candidate set (``exact=True``). The rover
relocalization mode can build an IVF-PQ index for the planet-scale gallery (``exact=False``,
faiss only). The numpy fallback keeps the laptop tests backend-free.
"""

from __future__ import annotations

import numpy as np


def _l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


class VectorIndex:
    def __init__(self, dim: int, *, exact: bool = True):
        self.dim = dim
        self.exact = exact
        self._faiss = None
        self._index = None
        self._gallery: np.ndarray | None = None  # numpy fallback store
        self._ids: np.ndarray | None = None

    def build(self, embeddings: np.ndarray, ids: np.ndarray | None = None) -> VectorIndex:
        emb = _l2norm(np.asarray(embeddings, np.float32))
        self._ids = np.arange(len(emb)) if ids is None else np.asarray(ids)
        try:  # faiss path (Spark/cloud)
            import faiss  # type: ignore

            self._faiss = faiss
            if self.exact:
                idx = faiss.IndexFlatIP(self.dim)
            else:  # IVF-PQ for the planet-scale rover gallery
                quant = faiss.IndexFlatIP(self.dim)
                nlist = max(1, int(np.sqrt(len(emb))))
                idx = faiss.IndexIVFPQ(quant, self.dim, nlist, 8, 8)
                idx.train(emb)
            idx.add(emb)
            self._index = idx
        except Exception:  # numpy fallback (laptop)
            self._gallery = emb
        return self

    def search(self, query: np.ndarray, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
        """Return (scores, ids) of the top-k matches per query row."""
        q = _l2norm(np.atleast_2d(np.asarray(query, np.float32)))
        if self._index is not None:  # faiss
            scores, idx = self._index.search(q, k)
            return scores, self._ids[idx]
        assert self._gallery is not None, "index not built"
        sims = q @ self._gallery.T
        order = np.argsort(-sims, axis=1)[:, :k]
        scores = np.take_along_axis(sims, order, axis=1)
        return scores, self._ids[order]

    def __len__(self) -> int:
        if self._gallery is not None:
            return len(self._gallery)
        return 0 if self._index is None else self._index.ntotal
