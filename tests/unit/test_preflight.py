from __future__ import annotations

from velarya.cli.main import main
from velarya.cli.preflight import has_blocking, preflight_findings

_SPARK_CAPS = {"allow_train": True, "full_corpus": False}
_CLOUD_CAPS = {"allow_train": True, "full_corpus": True}


def test_preflight_blocks_training_without_shards():
    f = preflight_findings(
        profile_name="spark",
        capabilities=_SPARK_CAPS,
        fm_cfg={"size": "vit_b", "warm_start": "clay"},
        train_cfg={"shard_glob": None},
        cuda_available=True,
    )
    assert has_blocking(f)


def test_preflight_clean_with_shards_and_warmstart():
    f = preflight_findings(
        profile_name="spark",
        capabilities=_SPARK_CAPS,
        fm_cfg={"size": "vit_b", "warm_start": "clay"},
        train_cfg={"shard_glob": "/nvme/shards/*.tar"},
        cuda_available=True,
    )
    assert not has_blocking(f)


def test_preflight_warns_vit_l_on_spark():
    f = preflight_findings(
        profile_name="spark",
        capabilities=_SPARK_CAPS,
        fm_cfg={"size": "vit_l", "warm_start": "clay"},
        train_cfg={"shard_glob": "/nvme/shards/*.tar"},
        cuda_available=True,
    )
    assert any("ViT-L on Spark" in x.message for x in f if x.severity == "warn")


def test_preflight_warns_from_scratch_vit_b():
    f = preflight_findings(
        profile_name="spark",
        capabilities=_SPARK_CAPS,
        fm_cfg={"size": "vit_b", "warm_start": None},
        train_cfg={"shard_glob": "/nvme/shards/*.tar"},
        cuda_available=True,
    )
    assert any("from-scratch" in x.message for x in f)


def test_preflight_dino_without_warmstart_from_warns():
    f = preflight_findings(
        profile_name="cloud",
        capabilities=_CLOUD_CAPS,
        fm_cfg={"size": "vit_b", "objective": "dino", "warm_start_from": None},
        train_cfg={"shard_glob": "s3://x/*.tar"},
        cuda_available=True,
    )
    assert any("warm_start_from" in x.message for x in f if x.severity == "warn")


def test_preflight_dino_vit_l_warns_maximal():
    f = preflight_findings(
        profile_name="cloud",
        capabilities=_CLOUD_CAPS,
        fm_cfg={"size": "vit_l", "objective": "dino", "warm_start_from": "/ckpt/mae.pt"},
        train_cfg={"shard_glob": "s3://x/*.tar"},
        cuda_available=True,
    )
    assert any("maximal" in x.message for x in f if x.severity == "warn")


def test_preflight_dino_vit_b_from_mae_is_clean():
    f = preflight_findings(
        profile_name="cloud",
        capabilities=_CLOUD_CAPS,
        fm_cfg={"size": "vit_b", "objective": "dino", "warm_start_from": "/ckpt/mae.pt"},
        train_cfg={"shard_glob": "s3://x/*.tar"},
        cuda_available=True,
    )
    assert not has_blocking(f)
    assert any("cheap path" in x.message for x in f)


def test_cli_preflight_laptop_runs(capsys):
    rc = main(["preflight", "profile=laptop"])
    out = capsys.readouterr().out
    assert rc in (0, 2)
    assert "preflight" in out.lower()


def test_cli_plan_corpus(capsys):
    rc = main(["plan-corpus", "sources=ctx_global,mola_megdr"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "ctx_global" in out
    assert "TOTAL" in out
