"""Synthetic descent-imagery pipeline (companion photometry spec).

Three-stage physical pipeline so synthetic frames are *physically valid* and transfer to
real Mars imagery: recover albedo (Stage A), forward-render via a regolith BRDF at the
target geometry (Stage B, Blender/MARTIAN), then apply descent-dependent atmosphere
(Stage C) and the camera/sensor chain (Stage D). The round-trip test is the first gate:
invert a real ortho to albedo, re-render at the original geometry, recover the input.

Python owns Stage A and Stages C/D; Blender owns Stage B. ``bpy`` is imported only inside
``synth.render``; everything else is laptop-testable on tiny synthetic arrays.
"""
