"""Camera / pose / terrain geometry shared by the full-pose nav heads and the real-frame benchmark.

Conventions (used everywhere in v2):
  * World = local ENU metres (x=East, y=North, z=Up), the INS nav frame.
  * Camera frame = OpenCV (x right, y down, z = optical axis).
  * A camera pose is (R_wc, C): R_wc rotates camera-frame vectors into the world; C is the camera
    centre in the world. A world point X projects via p_cam = R_wc.T @ (X - C).
"""

from velarya.geometry.camera import PinholeCamera
from velarya.geometry.se3 import exp_so3, log_so3, look_at, rot_x, rot_y, rot_z
from velarya.geometry.terrain import TerrainMap, render_view

__all__ = [
    "PinholeCamera",
    "TerrainMap",
    "exp_so3",
    "log_so3",
    "look_at",
    "render_view",
    "rot_x",
    "rot_y",
    "rot_z",
]
