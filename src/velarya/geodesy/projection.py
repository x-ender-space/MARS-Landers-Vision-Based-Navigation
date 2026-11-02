"""Equirectangular projection on the canonical Mars frame + round-trip validation.

The round-trip check (project a known control point to map coordinates and back, confirm it
returns) is the geodesy analogue of the photometry round-trip gate: if it is not tight, every
downstream coordinate is suspect.
"""

from __future__ import annotations

import math

from velarya.common.frames import MARS_EQUATORIAL_RADIUS_M, normalize_longitude_east


def equirectangular_forward(
    lat_deg: float, lon_deg: float, *, radius_m: float = MARS_EQUATORIAL_RADIUS_M
) -> tuple[float, float]:
    """(areocentric lat, east-lon) -> projected (x, y) meters. lon wrapped to [0,360)."""
    lon = normalize_longitude_east(lon_deg)
    lat = math.radians(lat_deg)
    lon_r = math.radians(lon)
    x = radius_m * lon_r * math.cos(0.0)  # standard parallel at equator
    y = radius_m * lat
    return x, y


def equirectangular_inverse(
    x: float, y: float, *, radius_m: float = MARS_EQUATORIAL_RADIUS_M
) -> tuple[float, float]:
    """Projected (x, y) meters -> (areocentric lat, east-lon) degrees."""
    lat = math.degrees(y / radius_m)
    lon = normalize_longitude_east(math.degrees(x / radius_m))
    return lat, lon


def validate_frame_roundtrip(
    control_points: list[tuple[float, float]], *, tol_m: float = 1e-3
) -> bool:
    """Project each (lat, lon) control point to meters and back; True if all within tol_m."""
    for lat, lon in control_points:
        x, y = equirectangular_forward(lat, lon)
        lat2, lon2 = equirectangular_inverse(x, y)
        # compare in meters (convert degree error via radius)
        dlat_m = abs(lat2 - lat) / 360.0 * (2 * math.pi * MARS_EQUATORIAL_RADIUS_M)
        dlon = abs(((lon2 - lon + 180) % 360) - 180)
        dlon_m = dlon / 360.0 * (2 * math.pi * MARS_EQUATORIAL_RADIUS_M)
        if dlat_m > tol_m or dlon_m > tol_m:
            return False
    return True
