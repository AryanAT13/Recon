import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from recon.anonymize import Anonymizer
from recon.bench.baseline import run_baseline
from recon.cli import app
from recon.data.manifest import Manifest
from recon.data.worlds import reference_strategy
from recon.evaluator.client import EvaluatorClient, EvaluatorError
from recon.evaluator.server import vault_path
from recon.judge.assess import approved, assess, holdout_check
from recon.ledger import Ledger

REFERENCE = reference_strategy(5).model_dump(mode="json", exclude_none=True)


def labels(snapshot: Manifest) -> list[str]:
    return Anonymizer(snapshot.tickers, 7).labels


def test_assess_records_every_step(home: Path, snapshot: Manifest) -> None:
    with (
        Ledger(home / "ledger.db") as ledger,
        EvaluatorClient(home, snapshot.id, 7, "r1") as client,
    ):
        broken = assess(ledger, "r1", client, {"family": "trend"}, labels(snapshot))
        result = assess(ledger, "r1", client, REFERENCE, labels(snapshot))
        kinds = [e.kind for e in ledger.events("r1")]
        backtest = next(ledger.events("r1", "backtest"))
    assert broken["stage"] == "compile" and broken["decision"] is None
    assert kinds == ["compile_failed", "attempt", "backtest", "assessment"]
    assert result["backtest_ref"] == backtest.seq
    assert result["gate"]["deflated_sharpe"]["n_trials"] == 1
    assert result["decision"]["action"] in {"approve", "end"}


def test_holdout_is_reserved_for_approved_strategies(home: Path, snapshot: Manifest) -> None:
    with (
        Ledger(home / "ledger.db") as ledger,
        EvaluatorClient(home, snapshot.id, 7, "r1") as client,
    ):
        with pytest.raises(PermissionError, match="approved"):
            holdout_check(ledger, "r1", client, REFERENCE, labels(snapshot))
        with pytest.raises(EvaluatorError, match="causality"):
            client.call("holdout_check", strategy=REFERENCE)
        client.call("check_causality", strategy=REFERENCE)
        answer = client.call("holdout_check", strategy=REFERENCE)
        assert answer["verdict"] in {"pass", "fail"}
        assert answer["queries_left_run"] == 4
        recorded = json.dumps([e.payload for e in ledger.events()])
    assert vault_path(home, snapshot.id).exists()
    assert "holdout_edge" not in recorded


def test_baseline_counts_every_random_attempt(home: Path, snapshot: Manifest) -> None:
    with Ledger(home / "ledger.db") as ledger:
        summary = run_baseline(home, ledger, snapshot.id, "base", seed=7, n=4)
        attempts = len(list(ledger.events("base", "attempt")))
    assert summary["tried"] == 4
    assert attempts == 4
    assert sum(v for k, v in summary["stages"].items() if k.startswith("decision_")) == 4


def test_cli_assess(
    home: Path, snapshot: Manifest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RECON_HOME", str(home))
    path = tmp_path / "ref.json"
    path.write_text(json.dumps(REFERENCE))
    runner = CliRunner()
    common = ["--snapshot", snapshot.id, "--run", "cli"]
    assessed = runner.invoke(app, ["strategy", "assess", str(path), *common])
    assert assessed.exit_code == 0, assessed.output
    assert json.loads(assessed.output)["stage"] == "judged"
    assert json.loads(assessed.output)["decision"]["action"] != "approve"
    refused = runner.invoke(app, ["holdout", "check", str(path), *common])
    assert refused.exit_code == 1
    assert "refused: only a strategy approved in this run" in refused.output


def test_approval_on_one_snapshot_does_not_open_another(home: Path, snapshot: Manifest) -> None:
    approval = {"snapshot": "elsewhere", "key": "k", "decision": {"action": "approve"}}
    with Ledger(home / "ledger.db") as ledger:
        ledger.append("r1", "assessment", approval)
        assert approved(ledger, "r1", "elsewhere", "k")
        assert not approved(ledger, "r1", snapshot.id, "k")
