"""Runs an experiment. Finished runs are skipped and interrupted ones resume where they stopped."""

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from recon.bench.baseline import run_baseline
from recon.config import ModelConfig, RunSpec, load_model_config
from recon.experiments.spec import Arm, ExperimentSpec, World
from recon.ledger import Ledger
from recon.llm.cassette import Mode
from recon.orchestrator import progress
from recon.orchestrator.graph import (
    compiled,
    drive,
    exclusive,
    open_services,
    start_record,
    thread,
)
from recon.strategy.language import INDICATORS
from recon.strategy.sample import CLASSIC

Echo = Callable[[str], None]


def run_id(arm: str, world: World) -> str:
    return f"{arm}-{world.tag}"


def prepare(root: Path, home: Path) -> None:
    """A run home shares the frozen snapshots but has its own ledger, vault and cassettes."""
    home.mkdir(parents=True, exist_ok=True)
    if not (home / "snapshots").exists():
        (home / "snapshots").symlink_to((root / "snapshots").resolve(), target_is_directory=True)


def research_spec(spec: ExperimentSpec, arm: Arm, snapshot: str) -> tuple[RunSpec, ModelConfig]:
    template = spec.template_spec()
    budgets = template.get("budgets", {})
    if arm.max_rounds is not None:
        budgets = budgets | {"max_rounds": arm.max_rounds}
    fixed = {"snapshot": snapshot, "autonomy": "benchmark", "risk_review": arm.risk_review}
    run = RunSpec.model_validate(template | fixed | {"budgets": budgets})
    models = load_model_config(run.models)
    if arm.primary is not None:
        chosen = {"primary": arm.primary, "backup": None}
        models = ModelConfig.model_validate(models.model_dump() | chosen)
    return run, models


def _drive(home: Path, run: str, mode: Mode) -> str:
    with exclusive(home, run), open_services(home, run, mode) as s, compiled(home) as graph:
        drive(graph, s, None if graph.get_state(thread(run)).created_at else {})
        return progress.run_status(s.ledger, home, run)


def _research(home: Path, run: str, spec: RunSpec, models: ModelConfig, mode: Mode) -> str:
    with Ledger(home / "ledger.db") as ledger:
        current = progress.run_status(ledger, home, run)
        if current in progress.ENDED:
            return current
        if current == "unknown":
            start_record(ledger, run, spec, models)
    return _drive(home, run, mode)


def _baseline(home: Path, run: str, spec: ExperimentSpec, arm: Arm, snapshot: str) -> str:
    seed = spec.template_spec()["seed"]
    with Ledger(home / "ledger.db") as ledger:
        if ledger.find(f"{run}/end") is None:
            menu = list(INDICATORS) if arm.ml else list(CLASSIC)
            found = run_baseline(home, ledger, snapshot, run, seed, arm.strategies, True, menu)
            payload = {"status": "complete", "baseline": found}
            ledger.append(run, "run_end", payload, key=f"{run}/end")
    return "complete"


def outcome(ledger: Ledger, run: str) -> list[Any]:
    """What a run concluded, without the parts that differ between a live call and a replay."""
    keys = ("cycle", "family", "outcome", "attempts", "key", "holdout", "lesson")
    end = ledger.find(f"{run}/end")
    cycles = [[e.payload[k] for k in keys] for e in ledger.events(run, "cycle_end")]
    return [cycles, None if end is None else end.payload["status"]]


def reproduce(root: Path, source: Path, run: str) -> dict[str, Any]:
    """Replays a finished run twice in fresh homes from its own cassettes; never calls a model."""
    with Ledger(source / "ledger.db", readonly=True) as ledger:
        start = ledger.find(f"{run}/start")
        assert start is not None
        spec = RunSpec.model_validate(start.payload["spec"])
        models = ModelConfig.model_validate(start.payload["models"])
        original = outcome(ledger, run)
    heads, outcomes = [], []
    for copy in ("replay-1", "replay-2"):
        home = source.with_name(f"{source.name}~{copy}")
        shutil.rmtree(home, ignore_errors=True)
        prepare(root, home)
        shutil.copytree(source / "cassettes" / run, home / "cassettes" / run)
        with Ledger(home / "ledger.db") as ledger:
            start_record(ledger, run, spec, models)
        _drive(home, run, "replay")
        with Ledger(home / "ledger.db", readonly=True) as ledger:
            heads.append(ledger.head())
            outcomes.append(outcome(ledger, run))
    return {
        "identical_ledgers": heads[0] == heads[1],
        "matches_original": outcomes[0] == outcomes[1] == original,
        "head": heads[0],
    }


def run_experiment(
    root: Path,
    spec: ExperimentSpec,
    snapshots: dict[str, str],
    mode: Mode,
    echo: Echo,
    only: str | None = None,
) -> None:
    """A run that fails is reported and left resumable; the others carry on."""
    for name, arm, world in spec.runs():
        if only is not None and name != only:
            continue
        home, run = spec.home(root, name, world), run_id(name, world)
        prepare(root, home)
        try:
            if arm.kind == "baseline":
                status = _baseline(home, run, spec, arm, snapshots[world.tag])
            else:
                status = _research(home, run, *research_spec(spec, arm, snapshots[world.tag]), mode)
        except Exception as exc:
            echo(f"{run}: stopped by {type(exc).__name__}: {exc}")
            continue
        echo(f"{run}: {status}")
        if spec.replay_check and arm.kind == "research" and status in progress.ENDED:
            with Ledger(home / "ledger.db") as ledger:
                key = f"{run}~replay/result"
                if (done := ledger.find(key)) is None:
                    try:
                        result = reproduce(root, home, run)
                    except Exception as exc:
                        result = {"identical_ledgers": False, "matches_original": False}
                        result["error"] = f"{type(exc).__name__}: {exc}"
                    done = ledger.append(f"{run}~replay", "reproducibility", result, key=key)
            echo(f"{run}: replayed twice, {done.payload}")
