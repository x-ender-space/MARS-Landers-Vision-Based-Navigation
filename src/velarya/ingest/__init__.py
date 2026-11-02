"""Data ingestion (Spark only; hard-gated off the laptop).

The TRN §17 data-source registry encoded in code (not prose), plus source adapters that
resolve products by footprint and download to a content-addressed cache, recording the
per-product license. The laptop can inspect the registry and plan a dry-run (byte accounting)
but cannot download — ``allow_download`` is false there.
"""

from velarya.ingest.adapters import SourceAdapter, plan_download
from velarya.ingest.registry import SOURCES, SourceSpec, get_source

__all__ = ["SOURCES", "SourceSpec", "get_source", "SourceAdapter", "plan_download"]
