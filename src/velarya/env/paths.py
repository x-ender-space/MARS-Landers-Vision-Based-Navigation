"""Path roots, resolved from config (never hardcoded).

Components ask for roots through :class:`Paths` so the same code addresses different
filesystems on laptop / Spark / cloud purely via ``conf/paths/*.yaml`` + env vars.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Paths:
    data_root: Path
    cache_root: Path
    shard_root: Path
    manifest_root: Path
    checkpoint_root: Path
    release_root: Path
    mlflow_uri: str

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> Paths:
        def p(key: str) -> Path:
            return Path(str(m[key])).expanduser()

        return cls(
            data_root=p("data_root"),
            cache_root=p("cache_root"),
            shard_root=p("shard_root"),
            manifest_root=p("manifest_root"),
            checkpoint_root=p("checkpoint_root"),
            release_root=p("release_root"),
            mlflow_uri=str(m["mlflow_uri"]),
        )
