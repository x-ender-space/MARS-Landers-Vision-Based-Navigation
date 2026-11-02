"""Smoke tests for the operator CLI verbs (all laptop-runnable self-tests / demos)."""

from __future__ import annotations

from velarya.cli.main import main


def test_distill_verb(capsys):
    assert main(["distill"]) == 0
    assert "teacher-match cos" in capsys.readouterr().out


def test_flywheel_verb(capsys):
    assert main(["flywheel"]) == 0
    assert "ran 5 stages" in capsys.readouterr().out


def test_calibrate_verb(capsys):
    assert main(["calibrate"]) == 0
    assert "recovered tau" in capsys.readouterr().out


def test_shardize_verb(capsys):
    assert main(["shardize"]) == 0
    assert "samples" in capsys.readouterr().out


def test_release_verb_roundtrip(tmp_path, capsys):
    art = tmp_path / "fm.pt"
    art.write_bytes(b"weights")
    rc = main(["release", f"artifacts=fm:{art}"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "verify=True" in out


def test_release_verb_needs_artifacts(capsys):
    assert main(["release"]) == 1
    assert "artifacts=" in capsys.readouterr().out


def test_sweep_verb_crater(capsys):
    assert main(["sweep", "param=crater"]) == 0
    assert "robustness sweep" in capsys.readouterr().out
