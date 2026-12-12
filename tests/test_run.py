import json
import re
import shutil
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from conftest import MODEL_CONFIG, ScriptedProvider
from typer.testing import CliRunner

from recon.agents import quant
from recon.agents.refs import ref
from recon.agents.reporter import CandidateNote, MemoDraft
from recon.cli import app
from recon.config import Budgets, RunSpec
from recon.data.manifest import Manifest
from recon.evaluator.client import EvaluatorClient
from recon.ledger import Ledger
from recon.llm.providers import Completion, Request
from recon.orchestrator.graph import (
    compiled,
    drive,
    exclusive,
    open_services,
    running_pid,
    start_record,
    status,
    thread,
)
from recon.orchestrator.memo import Block, build_memo, consistency, verify_claims
from recon.orchestrator.supervisor import lesson, resting, stop_reason

REVISION = {
    "family": "breakout",
    "entry": {"op": "gt", "left": {"ind": "close"}, "right": {"ind": "highest", "window": 20}},
    "exit": {"op": "lt", "left": {"ind": "close"}, "right": {"ind": "lowest", "window": 10}},
    "atr_stop": 2,
}
OBJECTION = re.compile(r"^- ([a-z_]+) \((?:low|medium|high|severe)\):", re.M)


class Desk(ScriptedProvider):
    """Replies chosen from the prompt alone, so a resumed run hears exactly the same answers."""

    def complete(self, model: str, request: Request) -> Completion:
        self.requests.append(request)
        reply: dict[str, Any]
        if request.system.startswith("You are the Quant"):
            reply = {
                "action": "propose",
                "family": "breakout",
                "thesis": "Breakouts above the prior high continue.",
                "strategy": quant.TEMPLATES["breakout"],
            }
            if "revise your last strategy" in request.prompt:
                codes = OBJECTION.findall(request.prompt.split("Objections", 1)[1])
                reply["strategy"] = REVISION
                reply["responses"] = [
                    {"code": c, "response": "Shorter windows give more trades."} for c in codes
                ]
        elif request.system.startswith("You are the Risk Manager"):
            reply = {"objections": [], "veto": False}
        else:
            return Completion("not json", 100, 50)
        return Completion(json.dumps(reply), 100, 50)


@pytest.fixture
def desk(monkeypatch: pytest.MonkeyPatch) -> Desk:
    provider = Desk()
    monkeypatch.setattr("recon.llm.router.build_provider", lambda name, retry: provider)
    return provider


def write_spec(directory: Path, snapshot: str, autonomy: str = "benchmark") -> Path:
    models = directory / "models.yaml"
    models.write_text(yaml.safe_dump(MODEL_CONFIG.model_dump(mode="json")))
    spec = {
        "snapshot": snapshot,
        "seed": 7,
        "autonomy": autonomy,
        "brief": {"allowed_families": ["breakout", "trend"]},
        "budgets": {"max_cycles": 2, "max_rounds": 2, "max_strategies": 10},
        "models": str(models),
    }
    path = directory / f"run-{autonomy}.yaml"
    path.write_text(yaml.safe_dump(spec))
    return path


def begin(home: Path, run: str, spec_path: Path) -> None:
    spec = RunSpec.model_validate(yaml.safe_load(spec_path.read_text()))
    with Ledger(home / "ledger.db") as ledger:
        start_record(ledger, run, spec, MODEL_CONFIG)


def go(home: Path, run: str, **kwargs: Any) -> str:
    with exclusive(home, run), open_services(home, run, "live") as s, compiled(home) as graph:
        payload = None if graph.get_state(thread(run)).created_at else {}
        drive(graph, s, payload, **kwargs)
        return status(s.ledger, graph, home, run)


def outcome(home: Path, run: str) -> tuple[str, list[tuple[Any, ...]], str]:
    with Ledger(home / "ledger.db", readonly=True) as ledger, compiled(home) as graph:
        cycles = [
            tuple(e.payload[k] for k in ("cycle", "family", "outcome", "attempts", "key", "lesson"))
            for e in ledger.events(run, "cycle_end")
        ]
        memo = (home / "runs" / run / "memo.md").read_text().split("## Reliability")[0]
        return status(ledger, graph, home, run), cycles, memo


def cycle_summary(**overrides: Any) -> dict[str, Any]:
    return {"family": "trend", "outcome": "ended", "attempts": 1, "holdout": None} | overrides


@pytest.mark.parametrize(
    ("cycles", "budgets", "expected"),
    [
        ([], Budgets(), None),
        ([cycle_summary(holdout="pass")], Budgets(promote_target=1), "promotion target reached"),
        ([cycle_summary()] * 2, Budgets(max_cycles=2), "cycle budget spent"),
        ([cycle_summary(attempts=3)] * 2, Budgets(max_strategies=6), "strategy budget spent"),
        ([cycle_summary()] * 2, Budgets(), "no ideas left: every allowed family is resting"),
        (
            [cycle_summary(family=None, outcome="declined", attempts=0)] * 2,
            Budgets(),
            "no ideas left: the Quant declined twice in a row",
        ),
    ],
)
def test_supervisor_stops_on_budgets_targets_and_exhausted_ideas(
    cycles: list[dict[str, Any]], budgets: Budgets, expected: str | None
) -> None:
    assert stop_reason(cycles, budgets, ["trend"]) == expected


def test_failing_families_rest_and_lessons_come_from_codes() -> None:
    assert resting([cycle_summary(), cycle_summary()]) == {"trend"}
    assert resting([cycle_summary(), cycle_summary(holdout="pass")]) == set()
    round_ = {
        "gate": {
            "checks": [{"name": "enough_trades", "passed": False}],
            "deflated_sharpe": {"probability": 0.5},
            "reality_check": {"p_value": 0.01},
        },
        "objections": [{"code": "too_few_trades", "severity": "high"}],
        "decision": {"reason": "debate rounds exhausted"},
    }
    text = lesson(3, "trend", "ended", [round_], None)
    assert text == (
        "cycle 3, trend: ended after 1 round(s); arbiter: debate rounds exhausted; "
        "gate failed enough_trades, luck_deflated_sharpe; objections too_few_trades (high)"
    )
    assert lesson(4, None, "declined", [], None) == "cycle 4: the Quant declined to propose"


def candidate_ledger(ledger: Ledger) -> tuple[list[dict[str, Any]], int, int]:
    """A run whose second round was approved after the Quant answered one objection."""
    result = {
        "metrics": {"sharpe": 1.2, "ann_return": 0.08, "max_drawdown": -0.12},
        "benchmark": {"sharpe": 0.6},
        "trades": {"count": 42},
        "share_positive_years": 0.75,
        "yearly": [{"sharpe": 0.9}, {"sharpe": None}],
        "cost_sensitivity": {"2x": 0.9, "3x": 0.7},
    }
    gate = {"deflated_sharpe": {"probability": 0.97}, "reality_check": {"p_value": 0.02}}
    objection = {"code": "concentrated", "severity": "medium", "source": "auto"}
    for r, key in ((1, "k1"), (2, "k2")):
        step = f"r1/c1/r{r}"
        attempt = {"key": key, "description": f"rule {r} with a 0.08 stop", "strategy": {}}
        ledger.append("r1", "attempt", attempt, key=f"{step}/attempt")
        payload = {"key": key, "result": result}
        backtest = ledger.append("r1", "backtest", payload, key=f"{step}/backtest")
        message = "most gains come from three assets"
        assessment = {"key": key, "gate": gate, "objections": [objection | {"message": message}]}
        ledger.append("r1", "assessment", assessment, key=f"{step}/assessment")
    answer = {"action": "propose", "responses": [{"code": "concentrated", "response": "Spread."}]}
    ledger.append("r1", "agent_output", {"output": answer}, key="r1/c1/r2/quant")
    usage = dict.fromkeys(("calls", "live", "cassette", "valid_calls", "failovers"), 4)
    usage |= dict.fromkeys(("outputs", "first_try", "repaired", "fallbacks"), 1)
    reliability = ledger.append("r1", "reliability", usage | {"fallbacks_by_role": {"quant": 1}})
    cycles = [
        {"cycle": 1, "family": "trend", "outcome": "approved", "attempts": 2, "key": "k2"}
        | {"holdout": "pass", "lesson": "cycle 1, trend: approved after 2 round(s)"}
    ]
    return cycles, backtest.seq, reliability.seq


def test_memo_cites_every_figure_and_passes_the_claim_verifier(ledger: Ledger) -> None:
    cycles, b, r = candidate_ledger(ledger)
    sharpe = ref(b, "result.metrics.sharpe")
    draft = MemoDraft(
        summary=f"One strategy survived, with a development Sharpe of {sharpe}.",
        candidates=[CandidateNote(key="k2", narrative=f"Its Sharpe of {sharpe} held up.")],
        rejected="The first version traded too rarely.",
        risks=["Gains lean on a handful of assets."],
    )
    blocks = build_memo(ledger, "r1", "snap", "cycle budget spent", cycles, draft, r)
    claims = verify_claims(blocks, ledger, "r1")
    assert claims.problems == []
    assert claims.comparisons == 1
    text = claims.text
    assert "Sharpe 1.2 against buy-and-hold 0.6 (above)" in text
    assert "rule 2 with a 0.08 stop" in text
    assert "Sharpe by year 0.9, n/a" in text
    assert "concentrated (medium): most gains come from three assets. Quant: Spread." in text
    assert "Accepted as a caveat." in text
    assert "Holdout: PASS" in text
    assert "{{" not in text


def test_claim_verifier_rejects_unbound_numbers_and_false_comparisons(ledger: Ledger) -> None:
    _, b, _ = candidate_ledger(ledger)
    left, right = f"{b}:result.metrics.sharpe", f"{b}:result.benchmark.sharpe"
    blocks = [
        Block("Roughly 3 in 4 years were positive.", strict=True),
        Block("Sharpe was 1.25 after costs."),
        Block(f"{{{{cmp:{left}|lt|{right}}}}} buy-and-hold"),
        Block(f"{{{{ref:{b}:result.metrics.alpha}}}}"),
        Block("Cycle 3 used 20-day windows on A07 in run `v1.2`."),
    ]
    problems = verify_claims(blocks, ledger, "r1").problems
    assert len(problems) == 4
    assert "no digits" in problems[0]
    assert "'1.25'" in problems[1]
    assert "is false" in problems[2]
    assert "no value" in problems[3]


def test_consistency_flags_sealed_figures_and_unjudged_strategies(ledger: Ledger) -> None:
    ledger.append("r1", "attempt", {"key": "lost"})
    ledger.append("r1", "holdout_verdict", {"key": "x", "holdout_edge": 0.4})
    ledger.append("r1", "cycle_end", {"cycle": 1, "attempts": 1, "calls": 99})
    problems = consistency(ledger, "r1", Budgets(max_model_calls_per_cycle=40))
    assert problems == [
        "strategies without a final verdict: ['lost']",
        "cycles [1] exceeded the model-call budget",
        "sealed holdout figures appear in events [2]",
    ]


@pytest.fixture
def cli_home(home: Path, snapshot: Manifest, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("RECON_HOME", str(home))
    monkeypatch.setenv("RECON_LLM_MODE", "live")
    yield home


def cli(*args: str) -> str:
    result = CliRunner().invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return result.output


def refused(*args: str) -> str:
    result = CliRunner().invoke(app, list(args))
    assert result.exit_code == 1, result.output
    return result.output


def test_benchmark_run_completes_and_publishes_a_verified_memo(
    cli_home: Path, snapshot: Manifest, desk: Desk, tmp_path: Path
) -> None:
    output = cli("run", "start", "--config", str(write_spec(tmp_path, snapshot.id)), "--run", "b1")
    assert "harvest: " in output
    assert "supervisor: stop (cycle budget spent)" in output
    assert output.strip().endswith("status: complete")
    memo = (cli_home / "runs" / "b1" / "memo.md").read_text()
    assert "## Rejected hypotheses" in memo and "Benchmark autonomy" in memo
    assert "{{" not in memo
    with Ledger(cli_home / "ledger.db", readonly=True) as ledger:
        assert ledger.find("b1/verify").payload["ok"] is True  # type: ignore[union-attr]
        assert ledger.find("b1/approval").payload["decision"] == "skipped"  # type: ignore[union-attr]
    assert "cycles 2/2" in cli("run", "status", "--run", "b1")
    assert "lesson: cycle 1, breakout" in cli("run", "inspect", "--run", "b1")
    assert "already exists" in refused(
        "run", "start", "--config", str(write_spec(tmp_path, snapshot.id)), "--run", "b1"
    )


def test_supervised_run_waits_for_a_human_and_approval_skips_the_exam(
    cli_home: Path, snapshot: Manifest, desk: Desk, tmp_path: Path
) -> None:
    spec = str(write_spec(tmp_path, snapshot.id, "supervised"))
    output = cli("run", "start", "--config", spec, "--run", "s1")
    assert output.strip().endswith("status: awaiting approval")
    run_dir = cli_home / "runs" / "s1"
    assert (run_dir / "memo.draft.md").exists() and not (run_dir / "memo.md").exists()
    assert "awaiting approval" in refused("run", "resume", "--run", "s1")

    output = cli("run", "approve", "--run", "s1", "--note", "read it")
    assert "approval: approve" in output and output.strip().endswith("status: approved")
    assert "Approved by a human reviewer." in (run_dir / "memo.md").read_text()
    assert "not awaiting approval" in refused("run", "reject", "--run", "s1")
    assert "did not pass the holdout" in refused(
        "run", "final-exam", "--run", "s1", "--key", "nope", "--yes"
    )
    with Ledger(cli_home / "ledger.db", readonly=True) as ledger:
        assert not any(ledger.events("s1", "final_exam"))

    cli("run", "start", "--config", spec, "--run", "s2")
    assert cli("run", "reject", "--run", "s2").strip().endswith("status: rejected")
    assert not (cli_home / "runs" / "s2" / "memo.md").exists()
    assert "approved" in refused("run", "final-exam", "--run", "s2", "--key", "nope", "--yes")
    listing = cli("run", "status")
    assert re.search(r"s1 +approved", listing) and re.search(r"s2 +rejected", listing)


class Crash(BaseException):
    """Stands in for kill -9: nothing in the process gets to clean up after it."""


def crashing_append(at: int) -> Callable[..., Any]:
    real, count = Ledger.append, 0

    def append(self: Ledger, *args: Any, **kwargs: Any) -> Any:
        nonlocal count
        count += 1
        if count == at:
            raise Crash
        return real(self, *args, **kwargs)

    return append


def test_resuming_after_a_crash_at_any_step_reaches_the_same_final_state(
    home: Path, snapshot: Manifest, desk: Desk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = write_spec(tmp_path, snapshot.id)
    pristine = tmp_path / "pristine"
    shutil.copytree(home, pristine)
    begin(home, "r1", spec)
    with Ledger(home / "ledger.db") as ledger:
        before = ledger.verify()
    assert go(home, "r1") == "complete"
    with Ledger(home / "ledger.db") as ledger:
        appends = ledger.verify() - before
    expected = outcome(home, "r1")

    real_append = Ledger.append
    for share in (0.15, 0.5, 0.85):
        crash_home = tmp_path / f"crash-{share}"
        shutil.copytree(pristine, crash_home)
        begin(crash_home, "r1", spec)
        monkeypatch.setattr(Ledger, "append", crashing_append(int(appends * share)))
        with pytest.raises(Crash):
            go(crash_home, "r1")
        monkeypatch.setattr(Ledger, "append", real_append)
        assert go(crash_home, "r1") == "complete"
        assert outcome(crash_home, "r1") == expected


def test_a_crashed_evaluator_is_restarted_and_the_step_retried(
    home: Path, snapshot: Manifest, desk: Desk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_call = EvaluatorClient.call
    killed: list[str] = []

    def call(self: EvaluatorClient, method: str, **params: Any) -> Any:
        if method == "backtest" and not killed:
            killed.append(method)
            assert self._proc is not None
            self._proc.kill()
            self._proc.wait()
        return real_call(self, method, **params)

    monkeypatch.setattr(EvaluatorClient, "call", call)
    begin(home, "r1", write_spec(tmp_path, snapshot.id))
    assert go(home, "r1") == "complete"
    with Ledger(home / "ledger.db", readonly=True) as ledger:
        assert len(list(ledger.events("r1", "evaluator_restarted"))) == 1
        assert ledger.find("r1/verify").payload["ok"] is True  # type: ignore[union-attr]


def test_pause_stops_at_a_step_boundary_and_resume_finishes(
    home: Path, snapshot: Manifest, desk: Desk, tmp_path: Path
) -> None:
    begin(home, "r1", write_spec(tmp_path, snapshot.id))

    def pause_after_harvest(node: str, values: Any) -> None:
        if node == "harvest":
            (home / "runs" / "r1" / "pause").touch()

    assert go(home, "r1", on_update=pause_after_harvest) == "paused"
    with Ledger(home / "ledger.db", readonly=True) as ledger:
        assert not any(ledger.events("r1", "cycle_end"))
    assert go(home, "r1") == "complete"


def test_a_causality_failure_halts_the_run_as_a_platform_error(
    home: Path, snapshot: Manifest, desk: Desk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_call = EvaluatorClient.call

    def call(self: EvaluatorClient, method: str, **params: Any) -> Any:
        answer = real_call(self, method, **params)
        return answer | {"passed": False} if method == "check_causality" else answer

    monkeypatch.setattr(EvaluatorClient, "call", call)
    begin(home, "r1", write_spec(tmp_path, snapshot.id))
    assert go(home, "r1") == "halted"


def test_a_pid_left_by_a_killed_process_does_not_block_the_run(home: Path) -> None:
    gone = subprocess.Popen(["true"])
    gone.wait()
    pid_file = home / "runs" / "r1" / "pid"
    pid_file.parent.mkdir(parents=True)
    pid_file.write_text(str(gone.pid))
    assert running_pid(home, "r1") is None
    with exclusive(home, "r1"):
        assert running_pid(home, "r1") is not None
    assert not pid_file.exists()
