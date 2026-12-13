"""WebDataset tar-shard writer/reader (stdlib tarfile + npy + json).

Matches the sample layout the FM loader expects (``<key>.npy`` + ``<key>.json``), so what is
written here streams directly through ``velarya.fm.data.webdataset_batches`` on Spark/cloud.
Pure stdlib, so the round trip is laptop-testable.
"""

from __future__ import annotations

import io
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ShardSample:
    key: str
    array: np.ndarray
    meta: dict


def write_shard(samples: list[ShardSample], path: str | Path) -> str:
    """Write samples to a tar shard; return the shard path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as tar:
        for s in samples:
            # npy member
            buf = io.BytesIO()
            np.save(buf, s.array.astype(np.float32))
            data = buf.getvalue()
            info = tarfile.TarInfo(f"{s.key}.npy")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            # json member
            jdata = json.dumps(s.meta, sort_keys=True).encode("utf-8")
            jinfo = tarfile.TarInfo(f"{s.key}.json")
            jinfo.size = len(jdata)
            tar.addfile(jinfo, io.BytesIO(jdata))
    return str(path)


def read_shard(path: str | Path) -> list[ShardSample]:
    """Read a tar shard back into samples (keyed by basename)."""
    path = Path(path)
    arrays: dict[str, np.ndarray] = {}
    metas: dict[str, dict] = {}
    with tarfile.open(path, "r") as tar:
        for member in tar.getmembers():
            f = tar.extractfile(member)
            if f is None:
                continue
            stem, ext = member.name.rsplit(".", 1)
            if ext == "npy":
                arrays[stem] = np.load(io.BytesIO(f.read()))
            elif ext == "json":
                metas[stem] = json.loads(f.read())
    return [
        ShardSample(key=k, array=arrays[k], meta=metas.get(k, {}))
        for k in sorted(arrays)
    ]
