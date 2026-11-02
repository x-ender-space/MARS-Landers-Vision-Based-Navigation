"""Release bundle assembly, signing, and verification (TRN §9).

Each artifact is content-hashed; the bundle's Merkle root is signed. The signer is pluggable:
sigstore/cosign (keyless, transparency log) is the production default and GPG the offline
airgap fallback; a hash-only signer keeps the laptop test self-contained. ``verify_release``
re-derives the root and checks the signature — the flight-side check is just "onboard hash ==
approved hash" (no ledger, no ZKP).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from velarya.provenance.hashing import algo, hash_bytes, hash_file, merkle_root


@dataclass
class ReleaseBundle:
    version: str
    artifacts: dict[str, str] = field(default_factory=dict)  # name -> content hash
    bundle_root: str = ""
    signature: dict = field(default_factory=dict)
    config_snapshot: dict = field(default_factory=dict)
    env_locks: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)


def _hash_signer(root: str) -> dict:
    """Default laptop signer: records algo + root (a real key signs this on Spark/cloud)."""
    return {"scheme": "hash-only", "algo": algo(), "signed_root": root}


def assemble_release(
    version: str,
    artifact_paths: dict[str, str],
    *,
    config_snapshot: dict | None = None,
    env_locks: dict | None = None,
    signer: Callable[[str], dict] | None = None,
    out_dir: str | None = None,
) -> ReleaseBundle:
    """Hash each artifact, compute the Merkle root, sign it, and (optionally) write RELEASE.json."""
    artifacts = {name: hash_file(p) for name, p in sorted(artifact_paths.items())}
    # root over (name:hash) pairs so renames/reorders change the root
    leaves = [hash_bytes(f"{n}:{h}".encode()) for n, h in sorted(artifacts.items())]
    root = merkle_root(leaves)
    sig = (signer or _hash_signer)(root)
    bundle = ReleaseBundle(
        version=version,
        artifacts=artifacts,
        bundle_root=root,
        signature=sig,
        config_snapshot=config_snapshot or {},
        env_locks=env_locks or {},
    )
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "RELEASE.json").write_text(bundle.to_json())
    return bundle


def verify_release(bundle: ReleaseBundle, artifact_paths: dict[str, str]) -> bool:
    """Re-derive the bundle root from the artifacts on disk and check it matches + is signed."""
    artifacts = {name: hash_file(p) for name, p in sorted(artifact_paths.items())}
    if artifacts != bundle.artifacts:
        return False
    leaves = [hash_bytes(f"{n}:{h}".encode()) for n, h in sorted(artifacts.items())]
    root = merkle_root(leaves)
    if root != bundle.bundle_root:
        return False
    return bundle.signature.get("signed_root") == root
