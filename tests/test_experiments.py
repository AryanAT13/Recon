from pathlib import Path

import pytest
import yaml
from conftest import MODEL_CONFIG, Desk

from recon.data.manifest import Manifest
from recon.experiments.report import report, wilson
from recon.experiments.runner import run_experiment
from recon.experiments.spec import ExperimentSpec, load_experiment
from recon.ledger import Ledger


def test_wilson_interval_matches_known_values() -> None:
    assert wilson(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson(0, 0) == (0.0, 1.0)


def test_every_shipped_experiment_config_loads() -> None:
    configs = sorted(Path("configs/experiments").glob("*.yaml"))
    specs = [load_experiment(p) for p in configs if p.name != "run_template.yaml"]
    assert {s.name for s in specs} >= {"null_world", "planted_power", "debate_ablation"}
    ablation = next(s for s in specs if s.name == "debate_ablation")
    assert ablation.arms["one_round_no_review"].risk_review == "off"


@pytest.fixture
def experiment(tmp_path: Path, snapshot: Manifest) -> ExperimentSpec:
    models = tmp_path / "models.yaml"
    models.write_text(yaml.safe_dump(MODEL_CONFIG.model_dump(mode="json")))
    template = tmp_path / "template.yaml"
    budgets = {"max_cycles": 2, "max_rounds": 2, "max_strategies": 10}
    allowed = {"allowed_families": ["breakout", "trend"]}
    template.write_text(
        yaml.safe_dump({"seed": 7, "brief": allowed, "budgets": budgets, "models": str(models)})
    )
    return ExperimentSpec.model_validate(
        {
            "name": "trial",
            "description": "A tiny experiment.",
            "base": snapshot.id,
            "template": str(template),
            "worlds": [{"beta": 0.0, "seed": 1}],
            "arms": {
                "crew": {},
                "silent": {"risk_review": "off", "max_rounds": 1},
                "random": {"kind": "baseline", "strategies": 4, "ml": True},
            },
            "replay_check": True,
        }
    )


def test_an_experiment_runs_every_arm_replays_and_resumes_without_new_work(
    home: Path, snapshot: Manifest, desk: Desk, experiment: ExperimentSpec
) -> None:
    lines: list[str] = []
    worlds = {"b000-s1": snapshot.id}
    run_experiment(home, experiment, worlds, "auto", lines.append)
    assert "crew-b000-s1: complete" in lines and "random-b000-s1: complete" in lines
    replayed = next(line for line in lines if line.startswith("crew-b000-s1: replayed"))
    assert "'identical_ledgers': True" in replayed and "'matches_original': True" in replayed

    crew = experiment.home(home, "crew", experiment.worlds[0])
    silent = experiment.home(home, "silent", experiment.worlds[0])
    assert (crew / "snapshots").is_symlink()
    with Ledger(silent / "ledger.db", readonly=True) as ledger:
        assessments = [e.payload for e in ledger.events(kind="assessment")]
        roles = {e.payload["role"] for e in ledger.events(kind="agent_output")}
        assert assessments and all(a["objections"] == [] for a in assessments)
        assert "risk_manager" not in roles
    with Ledger(crew / "ledger.db", readonly=True) as ledger:
        head = ledger.head()

    calls = len(desk.requests)
    run_experiment(home, experiment, worlds, "auto", lines.append)
    assert len(desk.requests) == calls
    with Ledger(crew / "ledger.db", readonly=True) as ledger:
        assert ledger.head() == head

    text = report(home, [experiment])
    assert "| crew | null | 1 | false discovery: 0/1 = 0% [0%, 79%]" in text
    assert "| crew-b000-s1 | True | True |" in text
    assert "| random-b000-s1 | complete | 4 |" in text
    assert "Causality bug suite" in text
