from __future__ import annotations

from velarya.cli.context import load_context
from velarya.cli.main import main


def test_load_context_laptop_default():
    ctx = load_context(["profile=laptop"])
    assert ctx.profile == "laptop"
    assert ctx.caps.allow_download is False
    assert ctx.caps.allow_train is False
    assert str(ctx.paths.data_root)


def test_load_context_spark_profile():
    ctx = load_context(["profile=spark"])
    assert ctx.profile == "spark"
    assert ctx.caps.allow_download is True
    assert ctx.caps.has_isis is True


def test_cli_info_runs(capsys):
    rc = main(["info", "profile=laptop"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "profile      : laptop" in out
    assert "allow_download: False" in out


def test_cli_ingest_blocked_on_laptop(capsys):
    rc = main(["ingest", "profile=laptop"])
    err = capsys.readouterr().err
    assert rc == 2  # clean guardrail exit, not a traceback
    assert "allow_download" in err


def test_cli_no_verb_prints_help(capsys):
    rc = main([])
    out = capsys.readouterr().out
    assert rc == 0
    assert "usage" in out.lower()
