"""Blender headless scene builder (Stage B) — runs INSIDE Blender on Spark only.

Invoked as ``blender -b -P scene_build.py -- <request.json>``. This is the only place ``bpy``
is imported; it never loads on the laptop (not imported by the package). It builds the DTM
mesh, sets the sun + camera (from instrument kernels), assigns the Hapke OSL shader (which
must numerically match velarya.synth.photometry.hapke), applies micro-relief, and renders a
linear-radiance EXR + shadow mask + depth AOV.

NOTE: kept as a thin, documented entry point; the OSL closure + mesh assembly are filled in
against the deployed Blender/MARTIAN version on Spark (build order step 4).
"""

from __future__ import annotations

import json
import sys


def main() -> None:  # pragma: no cover - executed only inside Blender on Spark
    import bpy  # noqa: F401  (only available inside Blender)

    argv = sys.argv[sys.argv.index("--") + 1 :]
    request = json.loads(open(argv[0]).read())  # noqa: F841  (consumed when filled in)

    # 1. DTM mesh from request["dtm_path"]
    # 2. sun from request["sun_dir"]; camera from kernel intrinsics
    # 3. Hapke OSL shader from request["hapke"] (parity-tested vs photometry.hapke)
    # 4. micro-relief from request["microrelief"]
    # 5. render -> request["out_dir"]/radiance.exr (+ shadow.png, depth.exr)
    raise NotImplementedError(
        "scene_build runs on Spark against the deployed Blender/MARTIAN; "
        "see build order step 4 in the implementation plan."
    )


if __name__ == "__main__":
    main()
