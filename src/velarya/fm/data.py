"""FM training data iterators.

Two backends behind one interface (selected by the profile's ``dataloader.backend``):
- ``fixtures``: in-memory synthetic batches (laptop tests + same-code-path smoke runs).
- ``webdataset``: tar shards on NVMe (Spark/cloud) — imported lazily so the laptop never
  needs the dependency.

A batch is ``(x, band_ids, gsd_m, aux)`` where ``aux`` carries the masked privileged targets.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class FMBatch:
    x: torch.Tensor  # (B, C, H, W)
    band_ids: torch.Tensor  # (C,)
    gsd_m: float
    ti_target: torch.Tensor  # (B,)
    ti_mask: torch.Tensor  # (B,) bool
    min_target: torch.Tensor  # (B,)
    min_mask: torch.Tensor  # (B,) bool


def fixtures_batches(
    *,
    n_batches: int = 4,
    batch_size: int = 2,
    bands: int = 2,
    hw: int = 32,
    gsd_m: float = 5.0,
    n_mineral_classes: int = 4,
    seed: int = 0,
) -> Iterator[FMBatch]:
    """Deterministic synthetic batches — no data, no network."""
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    for _ in range(n_batches):
        x = torch.randn(batch_size, bands, hw, hw, generator=g)
        ti = torch.randn(batch_size, generator=g)
        ti_mask = torch.ones(batch_size, dtype=torch.bool)  # THEMIS is global
        min_t = torch.tensor(rng.integers(0, n_mineral_classes, size=batch_size))
        # CRISM/OMEGA sparse: roughly half labeled
        min_mask = torch.tensor(rng.random(batch_size) < 0.5)
        yield FMBatch(
            x=x,
            band_ids=torch.arange(bands),
            gsd_m=gsd_m,
            ti_target=ti,
            ti_mask=ti_mask,
            min_target=min_t,
            min_mask=min_mask,
        )


def _collate(samples: list[tuple]) -> FMBatch:
    """Collate decoded (array, meta) samples into an FMBatch.

    ``array`` is (C, H, W) float32; ``meta`` carries gsd, band_ids, and the masked
    privileged targets (thermal inertia always present, mineral sparse).
    """
    arrs, metas = zip(*samples, strict=True)
    x = torch.from_numpy(np.stack(arrs).astype(np.float32))
    m0 = metas[0]
    band_ids = torch.as_tensor(m0["band_ids"], dtype=torch.long)
    gsd_m = float(m0["gsd"])
    ti = torch.tensor([float(m.get("thermal_inertia") or 0.0) for m in metas])
    ti_mask = torch.tensor([m.get("thermal_inertia") is not None for m in metas])
    mn = torch.tensor([int(m.get("mineral_class", 0)) for m in metas])
    mn_mask = torch.tensor([bool(m.get("has_mineral_label", False)) for m in metas])
    return FMBatch(
        x=x, band_ids=band_ids, gsd_m=gsd_m,
        ti_target=ti, ti_mask=ti_mask, min_target=mn, min_mask=mn_mask,
    )


def webdataset_batches(
    shard_glob: str,
    *,
    batch_size: int = 64,
    steps: int | None = None,
    shuffle: int = 1000,
    seed: int = 0,
) -> Iterator[FMBatch]:  # pragma: no cover - Spark/cloud only (needs shards)
    """Stream tar shards on NVMe into FMBatches (TRN §16.13).

    Shard sample layout (written by velarya.tiling): ``<key>.npy`` (the (C,H,W) tile) +
    ``<key>.json`` (meta: gsd, band_ids, aux targets). I/O, not FLOPs, is the SSL
    bottleneck, so shards are the mandatory training format.
    """
    import glob as _glob

    import webdataset as wds

    # WebDataset does not shell-expand globs; expand a wildcard pattern to an explicit list.
    if isinstance(shard_glob, str) and ("*" in shard_glob or "?" in shard_glob):
        shards = sorted(_glob.glob(shard_glob))
        if not shards:
            raise FileNotFoundError(f"no shards match {shard_glob!r}")
    else:
        shards = shard_glob

    def decode(sample):
        import io

        arr = np.load(io.BytesIO(sample["npy"]))
        meta = json.loads(sample["json"])
        return arr, meta

    ds = wds.WebDataset(shards, shardshuffle=True, seed=seed)
    if shuffle:
        ds = ds.shuffle(shuffle)
    ds = ds.map(decode).batched(batch_size, collation_fn=_collate)

    for i, batch in enumerate(ds):
        if steps is not None and i >= steps:
            return
        yield batch


def get_batches(backend: str, **kwargs) -> Iterator[FMBatch]:
    if backend == "fixtures":
        return fixtures_batches(**kwargs)
    if backend == "webdataset":
        return webdataset_batches(**kwargs)
    raise ValueError(f"unknown dataloader backend: {backend!r}")
