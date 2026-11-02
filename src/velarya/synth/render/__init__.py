"""Stage B forward render — geometry + shadows + Hapke shader.

The ``OrbitalRenderer`` protocol is the seam to the rest of the program (Head A imports it).
``FakeRenderer`` is the analytic-Hapke laptop stand-in (makes the round trip pixel-exact, so
it validates the *plumbing*); ``BlenderRenderer`` drives Blender/MARTIAN via subprocess on
Spark and validates *shader fidelity*. ``bpy`` is imported only inside the Blender scripts,
never here.
"""

from velarya.synth.render.renderer import (
    FakeRenderer,
    OrbitalRenderer,
    RenderedView,
    RenderTarget,
)

__all__ = ["FakeRenderer", "OrbitalRenderer", "RenderedView", "RenderTarget"]
