import shutil
from pathlib import Path

import pytest
from conftest import ScriptedProvider, agent_context
from typer.testing import CliRunner

from recon.agents import quant
from recon.agents.debate import run_cycle
from recon.anonymize import Anonymizer
from recon.cli import app
from recon.data.manifest import Manifest
from recon.evaluator.client import EvaluatorClient
from recon.ledger import Ledger
from recon.llm.providers import ProviderRejected

PROPOSAL = {
    "action": "propose",
    "family": "breakout",
    "thesis": "Breakouts above the prior high continue.",
    "strategy": quant.TEMPLATES["breakout"],
}


def cycle(
    home: Path, snapshot: Manifest, provider: ScriptedProvider, rounds: int
) -> tuple[str, Ledger]:
    ledger = Ledger(home / "ledger.db")
    labels = Anonymizer(snapshot.tickers, 7).labels
    base = quant.QuantInput(
        labels=labels, allowed=["breakout", "trend"], resting=[], brief=["note"]
    )
    with EvaluatorClient(home, snapshot.id, 7, "r1") as client:
        result = run_cycle(agent_context(ledger, provider), client, base, rounds)
    return result.outcome, ledger


def test_cycle_runs_every_check_and_records_each_step(home: Path, snapshot: Manifest) -> None:
    provider = ScriptedProvider()
    provider.by_role = {
        "Quant Researcher": [PROPOSAL],
        "Risk Manager": [{"objections": [], "veto": False}],
    }
    outcome, ledger = cycle(home, snapshot, provider, rounds=1)
    kinds = [e.kind for e in ledger.events("r1")]
    assert outcome in {"approved", "ended"}
    assert kinds.index("attempt") < kinds.index("backtest") < kinds.index("assessment")
    roles = [e.payload["role"] for e in ledger.events("r1", "agent_output")]
    assert roles == ["quant", "risk_manager"]
    (assessment,) = ledger.events("r1", "assessment")
    assert assessment.payload["veto"] is False


def test_unanswered_objections_end_the_cycle_through_the_fallback(
    home: Path, snapshot: Manifest
) -> None:
    provider = ScriptedProvider()
    provider.by_role = {
        "Quant Researcher": [PROPOSAL],
        "Risk Manager": [{"objections": [], "veto": False}],
    }
    outcome, ledger = cycle(home, snapshot, provider, rounds=3)
    (first,) = ledger.events("r1", "assessment")
    assert first.payload["decision"]["action"] == "revise"
    revision = list(ledger.events("r1", "agent_output"))[-1].payload
    assert (revision["role"], revision["fallback"]) == ("quant", True)
    assert outcome == "withdrawn"


def test_a_declining_quant_ends_the_cycle_without_trials(home: Path, snapshot: Manifest) -> None:
    provider = ScriptedProvider()
    provider.by_role = {
        "Quant Researcher": [{"action": "decline", "thesis": "Nothing sensible remains."}]
    }
    outcome, ledger = cycle(home, snapshot, provider, rounds=3)
    assert outcome == "declined"
    assert list(ledger.events("r1", "attempt")) == []


def test_cli_rerun_from_cassettes_makes_no_calls(
    home: Path, snapshot: Manifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RECON_HOME", str(home))
    recording = ScriptedProvider(replies=["not json"])
    monkeypatch.setattr("recon.llm.router.build_provider", lambda name, retry: recording)
    args = ["agents", "harvest", "--snapshot", snapshot.id, "--run", "r1"]
    first = CliRunner().invoke(app, [*args, "--llm-mode", "auto"])
    assert first.exit_code == 0, first.output
    assert len(recording.requests) == 3
    for path in home.glob("ledger.db*"):
        path.unlink()
    shutil.rmtree(home / "vault", ignore_errors=True)

    silent = ScriptedProvider(replies=[ProviderRejected("must not be called")])
    monkeypatch.setattr("recon.llm.router.build_provider", lambda name, retry: silent)
    second = CliRunner().invoke(app, [*args, "--llm-mode", "replay"])
    assert second.exit_code == 0, second.output
    assert silent.requests == []
    assert second.output.split("\nmodel calls")[0] == first.output.split("\nmodel calls")[0]
    assert "{'cassette': 3}" in second.output
