"""Gated crater catalog + 3D-2D correspondence matching.

The catalog holds craters with their world coordinates (and constellation descriptors). At
runtime only the spatial gate around the prior is searched (TRN §1: refine, don't search the
planet). Detected craters are matched to the gated subset by descriptor nearest-neighbor with
a ratio test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from velarya.head_b.crater_embed import constellation_descriptors


@dataclass
class Correspondence:
    image_uv: np.ndarray  # (2,) detected pixel
    world_xy: np.ndarray  # (2,) catalog world meters
    score: float


class CraterCatalog:
    def __init__(self, world_xy: np.ndarray, *, k: int = 6):
        self.world_xy = np.asarray(world_xy, float)  # (M, 2)
        self.k = k
        self.desc = constellation_descriptors(self.world_xy, k)

    def gated_subset(self, center_xy: np.ndarray, radius_m: float) -> np.ndarray:
        """Indices of catalog craters within ``radius_m`` of the prior center."""
        d = np.linalg.norm(self.world_xy - np.asarray(center_xy, float), axis=1)
        return np.where(d <= radius_m)[0]

    def match(
        self,
        det_uv: np.ndarray,
        det_world_guess: np.ndarray,
        gate_idx: np.ndarray,
        *,
        ratio: float = 0.8,
    ) -> list[Correspondence]:
        """Match detected craters to the gated catalog by descriptor similarity.

        ``det_world_guess`` are the detected craters' approximate world coords (from the prior
        projection) used to build their descriptors consistently with the catalog.
        """
        if gate_idx.size == 0 or len(det_uv) == 0:
            return []
        det_desc = constellation_descriptors(np.asarray(det_world_guess, float), self.k)
        cat_desc = self.desc[gate_idx]
        corrs: list[Correspondence] = []
        for i in range(len(det_uv)):
            d = np.linalg.norm(cat_desc - det_desc[i], axis=1)
            order = np.argsort(d)
            if len(order) == 1 or d[order[0]] < ratio * d[order[1]]:
                j = gate_idx[order[0]]
                corrs.append(
                    Correspondence(
                        image_uv=np.asarray(det_uv[i], float),
                        world_xy=self.world_xy[j],
                        score=float(1.0 / (1.0 + d[order[0]])),
                    )
                )
        return corrs
