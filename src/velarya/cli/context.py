"""Runtime context: compose the Hydra config, resolve the profile, build caps + paths.

Kept separate from argument parsing so verbs (and tests) can obtain a fully-resolved
:class:`Context` without going through the CLI.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from velarya.env.detect import detect_profile
from velarya.env.paths import Paths
from velarya.env.profiles import Capabilities


def _conf_dir() -> Path:
    """Locate the repo's ``conf/`` directory (works for an editable install)."""
    # src/velarya/cli/context.py -> repo root is three parents up from src/velarya
    here = Path(__file__).resolve()
    repo_root = here.parents[3]  # .../velarya
    return repo_root / "conf"


@dataclass
class Context:
    cfg: DictConfig
    caps: Capabilities
    paths: Paths

    @property
    def profile(self) -> str:
        return str(self.cfg.profile.name)


def load_context(overrides: Sequence[str] | None = None) -> Context:
    """Compose config with Hydra and resolve the runtime context.

    If no ``profile=`` override is supplied, the profile is auto-detected
    (:func:`velarya.env.detect.detect_profile`); the laptop default is the safe fallback.
    """
    from hydra import compose, initialize_config_dir

    overrides = list(overrides or [])
    if not any(o.startswith("profile=") for o in overrides):
        overrides = [f"profile={detect_profile()}", *overrides]

    with initialize_config_dir(version_base=None, config_dir=str(_conf_dir())):
        cfg = compose(config_name="config", overrides=overrides)

    caps = Capabilities.from_mapping(
        profile=str(cfg.profile.name),
        caps=OmegaConf.to_container(cfg.profile.capabilities, resolve=True),  # type: ignore[arg-type]
    )
    paths = Paths.from_mapping(OmegaConf.to_container(cfg.paths, resolve=True))  # type: ignore[arg-type]
    return Context(cfg=cfg, caps=caps, paths=paths)
