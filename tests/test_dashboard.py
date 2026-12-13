import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import Desk, begin, go, write_spec
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from recon.cli import app
from recon.data.manifest import Manifest
from recon.ledger import Ledger
from recon.orchestrator import progress

APP = Path(__file__).parents[1] / "src" / "recon" / "dashboard" / "app.py"


def test_status_is_read_from_the_ledger_alone(ledger: Ledger, tmp_path: Path) -> None:
    def status() -> str:
        return progress.run_status(ledger, tmp_path, "r1")

    assert status() == "unknown"
    ledger.append("r1", "run_started", {}, key="r1/start")
    assert status() == "interrupted"
    ledger.append("r1", "run_paused", {})
    assert status() == "paused"
    ledger.append("r1", "run_resumed", {})
    assert status() == "interrupted"
    ledger.append("r1", "approval_requested", {}, key="r1/approval-requested")
    assert status() == "awaiting approval"
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        (tmp_path / "runs" / "r1").mkdir(parents=True)
        (tmp_path / "runs" / "r1" / "pid").write_text(str(sleeper.pid))
        assert status() == "running"
    finally:
        sleeper.kill()
        sleeper.wait()
    ledger.append("r1", "approval", {"decision": "approve"}, key="r1/approval")
    ledger.append("r1", "run_end", {"status": "approved"}, key="r1/end")
    assert status() == "approved"


def test_debate_shows_a_cycle_that_is_still_in_progress(ledger: Ledger) -> None:
    proposal = {"output": {"action": "propose", "thesis": "t"}, "fallback": False}
    ledger.append("r1", "agent_output", proposal, key="r1/c1/r1/quant")
    (cycle,) = progress.debate(ledger, "r1")
    assert cycle.end is None
    (round_,) = cycle.rounds
    assert round_.quant == proposal and round_.assessment is None


@pytest.fixture
def finished(home: Path, snapshot: Manifest, desk: Desk, tmp_path: Path) -> Path:
    begin(home, "r1", write_spec(tmp_path, snapshot.id))
    assert go(home, "r1") == "complete"
    return home


def test_views_of_a_finished_run(finished: Path) -> None:
    with Ledger(finished / "ledger.db", readonly=True) as ledger:
        rows = progress.strategies(ledger, "r1")
        assert [(r["cycle"], r["round"]) for r in rows] == [(1, 1), (1, 2), (2, 1), (2, 2)]
        assert {"decision", "failed_checks", "objections", "rule", "sharpe"} <= rows[0].keys()
        result = ledger.event(rows[0]["backtest_seq"]).payload["result"]
        curves = progress.equity(result)
        assert len(curves["strategy"]) == len(curves["buy_and_hold"]) == result["days"]
        roles, fallbacks = progress.reliability(ledger, "r1")
        assert {r["role"] for r in roles} == {"harvester", "quant", "risk_manager", "reporter"}
        assert {f["role"] for f in fallbacks} == {"harvester", "reporter"}
        (run,) = progress.runs(ledger, finished)
        assert (run["kind"], run["status"], run["attempts"]) == (
            "research (benchmark)",
            "complete",
            4,
        )


def dashboard(home: Path, monkeypatch: pytest.MonkeyPatch, view: str = "Debate") -> AppTest:
    monkeypatch.setenv("RECON_HOME", str(home))
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    if view != "Debate":
        at.sidebar.radio(key="view").set_value(view).run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize("view", ["Debate", "Strategies", "Memo", "Reliability", "All runs"])
def test_every_dashboard_view_renders(
    finished: Path, monkeypatch: pytest.MonkeyPatch, view: str
) -> None:
    at = dashboard(finished, monkeypatch, view)
    text = " ".join(str(m.value) for m in at.markdown)
    if view == "Debate":
        assert "Round 1" in text and "model-written" in text
    if view == "Memo":
        assert "Research memo" in text and not at.button
    assert view == "All runs" or at.metric[0].value == "complete"


def test_approving_from_the_dashboard_matches_the_cli_exactly(
    home: Path, snapshot: Manifest, desk: Desk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    begin(home, "r1", write_spec(tmp_path, snapshot.id, "supervised"))
    assert go(home, "r1") == "awaiting approval"
    twin = tmp_path / "twin"
    shutil.copytree(home, twin)

    monkeypatch.setenv("RECON_HOME", str(home))
    result = CliRunner().invoke(app, ["run", "approve", "--run", "r1", "--note", "looks right"])
    assert result.exit_code == 0, result.output

    at = dashboard(twin, monkeypatch, "Memo")
    at.text_input(key="note-r1").input("looks right")
    at.button(key="approve").click().run()
    assert not at.exception, at.exception
    assert at.metric[0].value == "approved"

    with Ledger(home / "ledger.db") as cli_ledger, Ledger(twin / "ledger.db") as ui_ledger:
        assert cli_ledger.head() == ui_ledger.head()
    memo = Path("runs") / "r1" / "memo.md"
    assert (home / memo).read_text() == (twin / memo).read_text()
