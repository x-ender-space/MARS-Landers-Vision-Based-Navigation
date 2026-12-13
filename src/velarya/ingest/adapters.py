"""Source adapters + dry-run planning.

Adapters resolve products by footprint and download to a content-addressed cache (Spark). The
``download`` method asserts ``allow_download`` so it is impossible on the laptop. ``plan_download``
is the laptop-safe dry run: it lists what *would* be fetched + an estimated byte total before
any bytes move (the data-volume guard).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from velarya.env.profiles import Capabilities, Capability
from velarya.ingest.registry import SourceSpec, get_source


@dataclass
class DownloadItem:
    source_key: str
    product_id: str
    est_bytes: int
    license: str


class SourceAdapter(Protocol):
    spec: SourceSpec

    def resolve(self, bounds: tuple[float, float, float, float]) -> list[DownloadItem]: ...
    def download(self, item: DownloadItem, dest_dir: str, caps: Capabilities) -> str: ...


@dataclass
class FootprintQuery:
    minlat: float
    minlon: float
    maxlat: float
    maxlon: float


class BaseAdapter:
    """Common adapter behavior: capability-gated download + content-addressed dest."""

    def __init__(self, source_key: str):
        self.spec = get_source(source_key)

    def resolve(self, query: FootprintQuery) -> list[DownloadItem]:  # pragma: no cover
        raise NotImplementedError(
            f"{self.spec.key}: implement footprint resolution against {self.spec.tool} on Spark"
        )

    def download(
        self, item: DownloadItem, dest_dir: str, caps: Capabilities
    ) -> str:  # pragma: no cover
        caps.require(Capability.ALLOW_DOWNLOAD, action=f"ingest {item.source_key}")
        raise NotImplementedError(
            f"{self.spec.key}: implement the {self.spec.tool} fetch on Spark"
        )


def plan_download(items: list[DownloadItem]) -> dict:
    """Laptop-safe dry run: total bytes + per-license breakdown (no bytes moved)."""
    total = sum(i.est_bytes for i in items)
    by_license: dict[str, int] = {}
    for i in items:
        by_license[i.license] = by_license.get(i.license, 0) + i.est_bytes
    esa = [i for i in items if "ESA" in i.license]
    return {
        "n_items": len(items),
        "total_bytes": total,
        "total_gib": round(total / (1 << 30), 3),
        "by_license": by_license,
        "needs_license_review": [i.product_id for i in esa],  # ESA PSA terms (TRN §17.6)
    }
