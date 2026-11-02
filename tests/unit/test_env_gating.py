"""The environment guardrails are the load-bearing safety feature of Step 1."""

from __future__ import annotations

import pytest

from velarya.env.profiles import Capabilities, Capability, CapabilityError


def _laptop() -> Capabilities:
    return Capabilities.from_mapping(
        "laptop",
        {
            "allow_download": False,
            "allow_train": False,
            "has_isis": False,
            "has_blender": False,
            "full_corpus": False,
            "faiss_gpu": False,
        },
    )


def _spark() -> Capabilities:
    return Capabilities.from_mapping(
        "spark",
        {
            "allow_download": True,
            "allow_train": True,
            "has_isis": True,
            "has_blender": True,
            "full_corpus": False,
            "faiss_gpu": True,
        },
    )


def test_laptop_forbids_download_and_train():
    caps = _laptop()
    with pytest.raises(CapabilityError, match="allow_download"):
        caps.require(Capability.ALLOW_DOWNLOAD, action="velarya ingest")
    with pytest.raises(CapabilityError, match="allow_train"):
        caps.require(Capability.ALLOW_TRAIN)


def test_spark_grants_download_and_train():
    caps = _spark()
    caps.require(Capability.ALLOW_DOWNLOAD)  # must not raise
    caps.require(Capability.ALLOW_TRAIN)
    assert caps.has(Capability.HAS_ISIS)


def test_full_corpus_only_on_cloud():
    assert not _spark().has(Capability.FULL_CORPUS)


def test_detect_profile_defaults_to_laptop(monkeypatch):
    from velarya.env import detect

    monkeypatch.delenv("VELARYA_PROFILE", raising=False)
    monkeypatch.setattr(detect.shutil, "which", lambda _: None)
    monkeypatch.setattr(detect, "_gpu_name", lambda: "")
    assert detect.detect_profile() == "laptop"


def test_detect_profile_env_override_wins(monkeypatch):
    from velarya.env import detect

    monkeypatch.setenv("VELARYA_PROFILE", "cloud")
    assert detect.detect_profile() == "cloud"


def test_detect_profile_gb10_is_spark(monkeypatch):
    from velarya.env import detect

    monkeypatch.delenv("VELARYA_PROFILE", raising=False)
    monkeypatch.setattr(detect, "_gpu_name", lambda: "NVIDIA GB10")
    assert detect.detect_profile() == "spark"
