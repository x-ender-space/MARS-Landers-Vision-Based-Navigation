from __future__ import annotations

from velarya.fm.backbone import FMConfig
from velarya.fm.data import fixtures_batches, get_batches
from velarya.fm.train import TrainConfig, train_fm


def test_train_fm_runs_and_loss_finite():
    batches = list(fixtures_batches(n_batches=4, batch_size=2, bands=2, hw=32))
    _, state = train_fm(FMConfig.nano(), batches, TrainConfig(seed=0))
    assert state.step == 4
    import math

    assert all(not math.isnan(v) for v in state.losses)  # no NaN


def test_train_fm_is_deterministic_for_same_seed():
    def run():
        batches = list(fixtures_batches(n_batches=3, seed=7))
        _, st = train_fm(FMConfig.nano(), batches, TrainConfig(seed=42))
        return st.losses

    assert run() == run()


def test_get_batches_unknown_backend_raises():
    import pytest

    with pytest.raises(ValueError, match="unknown dataloader backend"):
        list(get_batches("nope"))
