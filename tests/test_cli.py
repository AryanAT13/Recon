from pathlib import Path

import pytest
from typer.testing import CliRunner

from recon.cli import app
from recon.data.manifest import Manifest

runner = CliRunner()


@pytest.fixture(autouse=True)
def recon_home(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECON_HOME", str(home))


def test_freeze_refuses_to_replace_existing_snapshot(snapshot: Manifest, tmp_path: Path) -> None:
    config = tmp_path / "data.yaml"
    config.write_text(
        "name: test\nstart: 2012-01-01\nend: 2014-01-01\nuniverse: {AAPL: [Apple], KO: [Coke]}\n"
    )
    result = runner.invoke(app, ["data", "freeze", "--config", str(config)])
    assert result.exit_code == 1
    assert snapshot.id in result.output


def test_tools_run_records_and_ledger_verifies(snapshot: Manifest) -> None:
    result = runner.invoke(
        app, ["tools", "run", "correlation_structure", "--snapshot", snapshot.id, "--record", "r1"]
    )
    assert result.exit_code == 0, result.output
    assert "recorded as ledger event 1" in result.output
    assert "leak-lint: clean" in result.output
    verify = runner.invoke(app, ["ledger", "verify"])
    assert verify.exit_code == 0 and "ok: 1 events" in verify.output


def test_config_check_rejects_invalid_spec(tmp_path: Path) -> None:
    bad = tmp_path / "run.yaml"
    bad.write_text("snapshot: s\nseed: 1\nmodel: {model: m}\nbudgets: {max_rounds: 0}\n")
    assert runner.invoke(app, ["config", "check", str(bad)]).exit_code != 0
