import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from conftest import Desk, begin, go, write_spec
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from recon.cli import app
from recon.dashboard import figures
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


def test_trace_telemetry_and_statistical_curves(finished: Path) -> None:
    with Ledger(finished / "ledger.db", readonly=True) as ledger:
        lines = progress.trace(ledger, "r1")
        kinds = [line.split()[2] for line in lines]
        assert kinds[0] == "START" and kinds[-1] == "END"
        assert kinds.index("SUPERVISOR") < kinds.index("VERIFY") < kinds.index("GATE")
        assert all(line[:6].strip().isdigit() for line in lines)
        t = progress.telemetry(ledger, "r1")
        assert t.tokens_in > 0 and t.fallbacks == 2 and t.last_event.endswith("run_end")
    assert progress.drawdown([1.0, 1.2, 0.9, 1.5]) == pytest.approx([0, 0, -0.25, 0])
    curve = progress.luck_curve(days=500, n_trials=8)
    assert len(curve) == 20 and curve[0] == (1, 0.0)
    assert all(a[1] < b[1] for a, b in zip(curve[1:], curve[2:], strict=False))


def test_links_point_back_to_what_each_step_used(finished: Path) -> None:
    with Ledger(finished / "ledger.db", readonly=True) as ledger:
        events = {e.seq: e for e in ledger.events("r1")}
        keyed = {e.key: e.seq for e in events.values()}
        links = progress.links(ledger, "r1")
    pairs = {(x.source, x.target): x.kind for x in links}
    assert all(x.target < x.source and x.target in events for x in links)
    assert pairs[keyed["r1/c1/r1/attempt"], keyed["r1/c1/r1/quant"]] == "derives"
    assert pairs[keyed["r1/c1/r2/quant"], keyed["r1/c1/r1/assessment"]] == "reads"
    assert pairs[keyed["r1/c2/r1/quant"], keyed["r1/c1/end"]] == "reads"
    assert pairs[keyed["r1/c2/r1/assessment"], keyed["r1/c1/r1/backtest"]] == "counts"
    assert pairs[keyed["r1/c2/r1/assessment"], keyed["r1/c2/r1/backtest"]] == "derives"
    assert "cites" in pairs.values()


def test_recorded_luck_tests_can_be_rebuilt_from_the_ledger(finished: Path) -> None:
    with Ledger(finished / "ledger.db", readonly=True) as ledger:
        for row in progress.strategies(ledger, "r1"):
            check = ledger.event(row["assessment_seq"]).payload["gate"]["reality_check"]
            maxima = progress.reality_null(ledger, row["assessment_seq"])
            beaten = int((maxima >= check["t_stat"]).sum())
            assert check["p_value"] == pytest.approx((1 + beaten) / (len(maxima) + 1), abs=1e-4)
        # the second cycle repeats the first one's strategies, and repeats are not new trials
        assert [r["trials"] for r in progress.search(ledger, "r1")] == [1, 2, 2, 2]


def test_stages_follow_the_run(ledger: Ledger, finished: Path) -> None:
    ledger.append("r9", "run_started", {}, key="r9/start")
    assert progress.stages(ledger, "r9")[:2] == [("harvest", "active"), ("cycle", "waiting")]
    ledger.append("r9", "agent_output", {}, key="r9/harvest/harvester")
    assert progress.stages(ledger, "r9")[:2] == [("harvest", "done"), ("cycle", "active")]
    with Ledger(finished / "ledger.db", readonly=True) as done:
        assert {state for _, state in progress.stages(done, "r1")} == {"done"}
        for _, role, body, value in progress.claims(done, "r1"):
            assert role in {"harvester", "risk_manager", "reporter"} and ":" in body
            assert float(value) is not None


def test_figures_are_well_formed_and_escape_model_text(finished: Path) -> None:
    with Ledger(finished / "ledger.db", readonly=True) as ledger:
        events = list(ledger.events("r1"))
        links, search = progress.links(ledger, "r1"), progress.search(ledger, "r1")
        rows = progress.strategies(ledger, "r1")
        for row in rows:
            gate = ledger.event(row["assessment_seq"]).payload["gate"]
            row |= {"step": f"c{row['cycle']}/r{row['round']}", "family": "<b>&'\""}
            row["margins"] = figures.margins(gate, 0.95, 0.05)
            assert all(-1 <= margin <= 1 for margin, _ in row["margins"].values())
        result = ledger.event(rows[0]["backtest_seq"]).payload["result"]
    check = {"t_stat": 1.0, "p_value": 0.2, "trials": 3}
    run = {"experiment": "e", "arm": "a", "beta": 0.0, "seed": 1, "run": "r"}
    run |= {"tried": 1, "approved": 0, "holdout_passes": 0}
    drawn = [
        figures.provenance_ring(events, links, ("1", "events")),
        figures.gauntlet(rows, rows[0]["step"]),
        figures.luck_bar(search, progress.luck_curve(search[0]["days"], 4)),
        figures.sharpe_density(search[0]),
        figures.null_histogram(np.linspace(-1, 3, 50), check),
        figures.equity_curve(result),
        figures.timeline(events),
        figures.forest([("null", "crew", 0, 5, (0.0, 0.4))], {"crew": "#fff"}),
        figures.run_matrix([run]),
        figures.provenance_ring([], [], ()),
        figures.gauntlet([]),
        figures.luck_bar([], []),
        figures.timeline([]),
    ]
    for svg in drawn:
        ET.fromstring(svg)
    assert "&lt;b&gt;" in drawn[1]


def dashboard(home: Path, monkeypatch: pytest.MonkeyPatch, view: str = "Operations") -> AppTest:
    monkeypatch.setenv("RECON_HOME", str(home))
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    if view != "Operations":
        at.radio(key="view").set_value(view).run()
    assert not at.exception, at.exception
    return at


def shown(at: AppTest) -> str:
    return " ".join(str(e.value) for e in [*at.get("html"), *at.markdown])


@pytest.mark.parametrize(
    "view",
    [
        "Operations",
        "Debate",
        "Strategies",
        "Trace",
        "Memo",
        "Reliability",
        "Benchmarks",
        "All runs",
    ],
)
def test_every_dashboard_view_renders(
    finished: Path, monkeypatch: pytest.MonkeyPatch, view: str
) -> None:
    at = dashboard(finished, monkeypatch, view)
    text = shown(at)
    if view == "Operations":
        assert "Provenance" in text and "Gauntlet" in text and "run_end" in text
    if view == "Debate":
        assert "model-written" in text and "gate FAIL" in text and 'class="sev"' in text
    if view == "Memo":
        assert "Research memo" in text and not at.button
        assert "Claim Verifier: passed" in text and "Figures the models cited" in text
    if view == "Strategies":
        assert "deflated sharpe, P" in text and "reality check, p" in text
        at.selectbox(key="strategy").set_value("c2/r1").run()
        assert not at.exception and at.selectbox(key="strategy").value == "c2/r1"
    if view == "Trace":
        assert "START" in text and "JUDGE" in text and "COMPLETE" in text
        at.text_input[0].input("HOLDOUT").run()
        assert "JUDGE" not in shown(at)
    assert view in ("All runs", "Benchmarks") or 'class="state ended">complete<' in text


def test_model_text_cannot_inject_markup(finished: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hostile = "<img src=x onerror=alert(1)>"
    with Ledger(finished / "ledger.db") as ledger:
        start = ledger.find("r1/start")
        assert start is not None
        ledger.append("r2", "run_started", start.payload, key="r2/start")
        output = {"action": "propose", "family": "trend", "thesis": hostile}
        proposal = {"role": "quant", "output": output, "fallback": False, "attempts": 1}
        proposal |= {"reason": None, "first_try_valid": True}
        ledger.append("r2", "agent_output", proposal, key="r2/c1/r1/quant")
    text = shown(dashboard(finished, monkeypatch, "Debate"))
    assert hostile not in text and "&lt;img src=x" in text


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
    assert 'class="state ended">approved<' in shown(at)

    with Ledger(home / "ledger.db") as cli_ledger, Ledger(twin / "ledger.db") as ui_ledger:
        assert cli_ledger.head() == ui_ledger.head()
    memo = Path("runs") / "r1" / "memo.md"
    assert (home / memo).read_text() == (twin / memo).read_text()
