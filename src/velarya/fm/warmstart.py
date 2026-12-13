"""Warm-start from an Earth geospatial FM (TRN §16.2).

Continued SSL from CLAY / Prithvi / SatMAE on the channel-compatible optical bands converges
in days, not weeks — what makes Spark viable for a real model. The state-dict *loader* is
injected (a callable), so this module never downloads at import or test time; tests pass a
fake state dict. Only channel-specific and Mars-specific layers are reinitialized.
"""

from __future__ import annotations

from collections.abc import Callable

import torch.nn as nn

# Layers that must NOT be copied from an Earth FM (Mars-specific / channel-specific).
_REINIT_PREFIXES = ("embed.band_embed", "fuse.", "register")


def remap_to_mars(
    earth_sd: dict, model: nn.Module
) -> tuple[dict, list[str]]:
    """Filter an Earth state-dict to the keys that exist + match shape in ``model``.

    Returns the loadable sub-state-dict and the list of model keys left at their
    (re)initialized values (channel/Mars-specific layers + any shape-mismatched tensors).
    """
    model_sd = model.state_dict()
    loadable: dict = {}
    reinit: list[str] = []
    for k, v in model_sd.items():
        if any(k.startswith(pfx) for pfx in _REINIT_PREFIXES):
            reinit.append(k)
            continue
        ev = earth_sd.get(k)
        if ev is not None and tuple(ev.shape) == tuple(v.shape):
            loadable[k] = ev
        else:
            reinit.append(k)
    return loadable, reinit


def warm_start(
    model: nn.Module,
    *,
    loader: Callable[[], dict],
) -> list[str]:
    """Load remapped Earth weights into ``model``; return the list of reinitialized keys.

    ``loader`` is a no-arg callable returning an Earth FM state dict (injected so no network
    access happens here). Loading is non-strict by construction.
    """
    earth_sd = loader()
    loadable, reinit = remap_to_mars(earth_sd, model)
    model.load_state_dict(loadable, strict=False)
    return reinit
