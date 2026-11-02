"""Content hashing.

BLAKE3 is the primary hash (fast, parallel). Large rasters are hashed as a Merkle tree
over fixed-size chunks so partial re-reads and integrity checks are cheap. A SHA-256
fallback keeps the laptop test suite working if ``blake3`` is not installed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_blake3: Any = None
try:  # blake3 is in the dev/spark extras; fall back so core import never fails.
    from blake3 import blake3 as _blake3_impl

    _blake3 = _blake3_impl
    _HAS_BLAKE3 = True
except Exception:  # pragma: no cover - exercised only where blake3 is absent
    _HAS_BLAKE3 = False

CHUNK_SIZE = 1 << 20  # 1 MiB Merkle chunk
_PREFIX = "b3" if _HAS_BLAKE3 else "sha256"


def _new_hasher():
    return _blake3() if _HAS_BLAKE3 else hashlib.sha256()


def algo() -> str:
    """Name of the active hash algorithm (recorded in artifacts)."""
    return _PREFIX


def hash_bytes(data: bytes) -> str:
    h = _new_hasher()
    h.update(data)
    return f"{_PREFIX}:{h.hexdigest()}"


def hash_json_obj(obj: Any) -> str:
    """Hash a JSON-serializable object via its canonical (sorted, compact) encoding."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hash_bytes(blob.encode("utf-8"))


def _iter_chunks(path: Path, chunk: int) -> Iterable[bytes]:
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                return
            yield block


def merkle_root(chunk_hashes: list[str]) -> str:
    """Combine ordered chunk hashes into a single root hash (binary Merkle tree)."""
    if not chunk_hashes:
        return hash_bytes(b"")
    layer = [h.encode("utf-8") for h in chunk_hashes]
    while len(layer) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(layer), 2):
            pair = layer[i] + (layer[i + 1] if i + 1 < len(layer) else layer[i])
            nxt.append(hash_bytes(pair).encode("utf-8"))
        layer = nxt
    return layer[0].decode("utf-8")


def hash_file(path: str | Path, *, chunk: int = CHUNK_SIZE) -> str:
    """Content hash of a file. Merkle root over chunks for files larger than one chunk."""
    p = Path(path)
    chunk_hashes = [hash_bytes(block) for block in _iter_chunks(p, chunk)]
    if len(chunk_hashes) <= 1:
        return chunk_hashes[0] if chunk_hashes else hash_bytes(b"")
    return merkle_root(chunk_hashes)
