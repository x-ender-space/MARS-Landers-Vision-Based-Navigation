"""Vector index (FAISS) for coarse retrieval / rover relocalization (TRN §1, Phase 8).

Exact search on the small gated candidate set in the precision phase (no PQ quantization,
which caps fine accuracy); the global IVF-PQ index is reserved for the optional rover mode.
Uses faiss when available (Spark/cloud) and a numpy flat fallback on the laptop.
"""

from velarya.index.vector_index import VectorIndex

__all__ = ["VectorIndex"]
