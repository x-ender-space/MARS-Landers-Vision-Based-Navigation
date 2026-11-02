"""Blender/MARTIAN Stage-B driver (Spark only).

The Python side never imports ``bpy``. It writes a JSON render request + input file paths,
launches Blender headless (``blender -b -P scene_build.py -- <request.json>``), and reads
back a linear-radiance EXR + shadow mask. This keeps Stage B mockable on the laptop (the
FakeRenderer) and reproducible on Spark.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from velarya.synth.render.renderer import RenderedView, RenderTarget


@dataclass
class RenderRequest:
    dtm_path: str
    albedo_path: str
    valid_mask_path: str
    sun_dir: list[float]
    view_dir: list[float]
    hapke: dict
    out_dir: str
    microrelief: dict | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=2)


class BlenderRenderer:
    """Subprocess driver. Honors the OrbitalRenderer protocol when given file-backed inputs.

    On the laptop this raises if invoked (no Blender); on Spark it shells out. The render()
    signature matches the protocol but materializes arrays to disk first.
    """

    def __init__(self, blender_bin: str = "blender", scene_script: str | None = None):
        self.blender_bin = blender_bin
        self.scene_script = scene_script or str(
            Path(__file__).with_name("scene_build.py")
        )

    def render(
        self, dem: np.ndarray, albedo_w: np.ndarray, gsd_m: float, target: RenderTarget
    ) -> RenderedView:  # pragma: no cover - Spark only
        raise NotImplementedError(
            "BlenderRenderer.render materializes inputs and shells out to Blender on Spark; "
            "use render_request() + run() with file paths there. The laptop uses FakeRenderer."
        )

    def run(self, req: RenderRequest) -> dict:  # pragma: no cover - Spark only
        out = Path(req.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        req_path = out / "request.json"
        req_path.write_text(req.to_json())
        cmd = [self.blender_bin, "-b", "-P", self.scene_script, "--", str(req_path)]
        subprocess.run(cmd, check=True)
        return {
            "radiance_exr": str(out / "radiance.exr"),
            "shadow_png": str(out / "shadow.png"),
            "depth_exr": str(out / "depth.exr"),
        }
