"""Shared pytest fixtures: tiny synthetic stand-ins, no network, no GPU."""

from __future__ import annotations

import pytest

from velarya.common import testing as T


@pytest.fixture
def tile():
    return T.synthetic_tile(bands=1, hw=64, gsd_m=5.0, seed=0)


@pytest.fixture
def multiband_tile():
    return T.synthetic_tile(bands=3, hw=64, gsd_m=0.25, seed=1)


@pytest.fixture
def descent_frame():
    return T.synthetic_descent_frame(hw=64, altitude_m=1000.0, gsd_m=1.0, seed=2)


@pytest.fixture
def prior():
    return T.synthetic_prior(position_m=(100.0, 200.0, 1000.0), sigma_m=50.0)


@pytest.fixture
def dtm():
    return T.synthetic_dtm(hw=64, relief_m=50.0, seed=3)
