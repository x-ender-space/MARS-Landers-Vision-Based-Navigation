from __future__ import annotations

import math

import pytest

from velarya.common import frames


def test_frame_hash_is_stable_and_short():
    h1 = frames.CANONICAL.content_hash()
    h2 = frames.CanonicalFrame().content_hash()
    assert h1 == h2 == frames.FRAME_HASH
    assert len(frames.FRAME_HASH) == 16


def test_latitude_conversions_roundtrip():
    for lat in (-80.0, -10.0, 0.0, 22.5, 60.0):
        back = frames.areocentric_to_areographic(frames.areographic_to_areocentric(lat))
        assert math.isclose(back, lat, abs_tol=1e-9)


def test_areocentric_below_areographic_in_north():
    # areocentric latitude is smaller in magnitude than areographic (oblate planet)
    assert frames.areographic_to_areocentric(45.0) < 45.0


def test_longitude_normalized_east():
    assert frames.normalize_longitude_east(-10.0) == pytest.approx(350.0)
    assert frames.normalize_longitude_east(370.0) == pytest.approx(10.0)


def test_assert_frame_rejects_mismatch():
    frames.assert_frame(frames.FRAME_HASH)  # ok
    with pytest.raises(ValueError, match="frame_hash mismatch"):
        frames.assert_frame("deadbeefdeadbeef")
