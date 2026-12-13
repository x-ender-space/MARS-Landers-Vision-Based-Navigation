"""Precision-landing components: hazard detection, attitude, velocimetry, guidance.

Each module is standalone (pure numpy, no cross-imports beyond the estimator/align it explicitly reuses)
so a component can be used on its own or composed into the full descent GN&C loop.
"""
