import json
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
import yaml
from dotenv import load_dotenv

from recon.agents.commands import agents_app, models_app
from recon.anonymize import Anonymizer, LeakLint
from recon.bench.baseline import run_baseline
from recon.config import load_run_spec, recon_home
from recon.dashboard import THEME
from recon.data.acquire import download
from recon.data.manifest import SnapshotSpec, list_manifests, read_manifest
from recon.data.snapshot import freeze, load_prices
from recon.data.worlds import make_world, reference_strategy
from recon.evaluator.client import EvaluatorClient, EvaluatorError, recorded_call
from recon.evaluator.stats import TOOLS
from recon.experiments.report import report
from recon.experiments.runner import run_experiment
from recon.experiments.spec import load_experiment
from recon.judge.assess import assess, holdout_check
from recon.ledger import Ledger
from recon.llm.cassette import resolve_mode
from recon.orchestrator.commands import run_app
from recon.strategy.compiler import CompileFailed, compile_strategy

app = typer.Typer(no_args_is_help=True, help="Recon research harness.")
data_app = typer.Typer(no_args_is_help=True, help="Freeze and inspect market snapshots.")
ledger_app = typer.Typer(no_args_is_help=True, help="Inspect the append-only ledger.")
tools_app = typer.Typer(no_args_is_help=True, help="Call evaluator statistics tools.")
config_app = typer.Typer(no_args_is_help=True, help="Validate configuration files.")
strategy_app = typer.Typer(no_args_is_help=True, help="Compile and test strategies.")
world_app = typer.Typer(no_args_is_help=True, help="Build synthetic benchmark worlds.")
holdout_app = typer.Typer(no_args_is_help=True, help="Spend sealed holdout queries and the exam.")
bench_app = typer.Typer(no_args_is_help=True, help="Agent-free baselines.")
experiment_app = typer.Typer(no_args_is_help=True, help="Run experiments and write the results.")
app.add_typer(data_app, name="data")
app.add_typer(ledger_app, name="ledger")
app.add_typer(tools_app, name="tools")
app.add_typer(config_app, name="config")
app.add_typer(strategy_app, name="strategy")
app.add_typer(world_app, name="world")
app.add_typer(holdout_app, name="holdout")
app.add_typer(bench_app, name="bench")
app.add_typer(experiment_app, name="experiment")
app.add_typer(models_app, name="models")
app.add_typer(agents_app, name="agents")
app.add_typer(run_app, name="run")


@app.callback()
def main() -> None:
    load_dotenv(Path(".env"))


@app.command("dashboard")
def dashboard(port: int = 8501) -> None:
    """Open the read-only dashboard on this machine only, with Streamlit's telemetry off."""
    script = Path(__file__).parent / "dashboard" / "app.py"
    command = [sys.executable, "-m", "streamlit", "run", str(script), "--server.port", str(port)]
    command += ["--server.address", "localhost", "--server.headless", "true"]
    command += ["--browser.gatherUsageStats", "false"]
    command += [arg for key, value in THEME.items() for arg in (f"--theme.{key}", value)]
    raise typer.Exit(subprocess.call(command))


def _ledger_path() -> Path:
    return recon_home() / "ledger.db"


@data_app.command("freeze")
def data_freeze(
    config: Annotated[Path, typer.Option(exists=True)] = Path("configs/data.yaml"),
) -> None:
    """Download the universe in CONFIG and freeze it as an immutable snapshot."""
    spec = SnapshotSpec.model_validate(yaml.safe_load(config.read_text()))
    # Yahoo prices vary per request, so a re-freeze would reset the trial count and final exam
    existing = [m.id for m in list_manifests(recon_home()) if m.name == spec.name]
    if existing:
        typer.echo(f"refusing: snapshot {existing[0]} already holds {spec.name!r}", err=True)
        raise typer.Exit(1)
    typer.echo(f"downloading {len(spec.universe)} tickers, {spec.start} to {spec.end} ...")
    manifest = freeze(
        download(spec),
        name=spec.name,
        universe=spec.universe,
        windows=spec.windows,
        kind="real",
        source="yfinance, auto-adjusted daily bars",
        home=recon_home(),
    )
    typer.echo(f"snapshot {manifest.id}: {manifest.n_days} days, {len(manifest.tickers)} tickers")
    for name, window in manifest.windows.items():
        typer.echo(f"  {name:8} {window.start} .. {window.end}")


@data_app.command("list")
def data_list() -> None:
    for m in list_manifests(recon_home()):
        typer.echo(
            f"{m.id}  {m.kind:9}  {m.n_days} days  {len(m.tickers)} tickers  {m.start}..{m.end}"
        )


@data_app.command("verify")
def data_verify(snapshot: str) -> None:
    """Re-hash a snapshot's prices and compare with its manifest."""
    home = recon_home()
    prices = load_prices(home, snapshot)
    manifest = read_manifest(home, snapshot)
    typer.echo(f"ok: {len(prices)} rows match sha256 {manifest.content_sha256}")


@ledger_app.command("verify")
def ledger_verify() -> None:
    """Recompute the hash chain over every event."""
    path = _ledger_path()
    if not path.exists():
        typer.echo(f"no ledger yet at {path}")
        return
    with Ledger(path, readonly=True) as ledger:
        count = ledger.verify()
        typer.echo(f"ok: {count} events, head {ledger.head()}")


@ledger_app.command("show")
def ledger_show(run: str | None = None, kind: str | None = None) -> None:
    with Ledger(_ledger_path(), readonly=True) as ledger:
        for e in ledger.events(run_id=run, kind=kind):
            typer.echo(
                f"{e.seq:>6}  {e.run_id}  {e.kind}  {e.hash[:12]}  {json.dumps(e.payload)[:120]}"
            )


@tools_app.command("list")
def tools_list() -> None:
    for name in TOOLS:
        typer.echo(name)


@tools_app.command("run")
def tools_run(
    tool: str,
    snapshot: Annotated[str, typer.Option()],
    seed: int = 7,
    params: Annotated[str, typer.Option(help="JSON object of tool arguments")] = "{}",
    record: Annotated[
        str | None, typer.Option(help="Record in the ledger under this run id")
    ] = None,
) -> None:
    """Run one statistics tool in a fresh evaluator process and leak-check its output."""
    home = recon_home()
    with EvaluatorClient(home, snapshot, seed) as client:
        if record:
            with Ledger(_ledger_path()) as ledger:
                event = recorded_call(ledger, record, client, tool, **json.loads(params))
            result = event.payload["result"]
            typer.echo(f"recorded as ledger event {event.seq}")
        else:
            result = client.call(tool, **json.loads(params))
    text = json.dumps(result, indent=2)
    typer.echo(text)
    findings = LeakLint(read_manifest(home, snapshot).universe).findings(text)
    typer.echo(f"leak-lint: {findings or 'clean'}")


@config_app.command("check")
def config_check(path: Path) -> None:
    typer.echo(load_run_spec(path).model_dump_json(indent=2))


@strategy_app.command("compile")
def strategy_compile(path: Path, snapshot: Annotated[str, typer.Option()]) -> None:
    """Validate a strategy file and print its canonical form and identity."""
    labels = Anonymizer(read_manifest(recon_home(), snapshot).tickers, seed=0).labels
    try:
        compiled = compile_strategy(json.loads(path.read_text()), labels)
    except CompileFailed as exc:
        for error in exc.errors:
            typer.echo(f"error at {error['loc']}: {error['message']}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"fingerprint {compiled.fingerprint}  skeleton {compiled.skeleton}")
    typer.echo(f"complexity {compiled.complexity}")
    typer.echo(compiled.description)
    typer.echo(compiled.strategy.model_dump_json(indent=2, exclude_none=True))


@strategy_app.command("backtest")
def strategy_backtest(path: Path, snapshot: Annotated[str, typer.Option()], seed: int = 7) -> None:
    """Prove causality, then backtest on the development window (daily series omitted)."""
    strategy = json.loads(path.read_text())
    with EvaluatorClient(recon_home(), snapshot, seed) as client:
        report = client.call("check_causality", strategy=strategy)
        typer.echo(
            f"causality: {'passed' if report['passed'] else 'FAILED'} at cuts {report['cuts']}"
        )
        if not report["passed"]:
            typer.echo(json.dumps(report["violations"], indent=2))
            raise typer.Exit(1)
        result = client.call("backtest", strategy=strategy)
    hidden = ("daily_returns", "benchmark_returns")
    typer.echo(json.dumps({k: v for k, v in result.items() if k not in hidden}, indent=2))


@world_app.command("make")
def world_make(
    base: Annotated[str, typer.Option(help="Snapshot whose dev window seeds the world")],
    seed: Annotated[int, typer.Option()],
    beta: Annotated[float, typer.Option(help="Planted momentum strength; 0 = null world")] = 0.0,
    lookback: int = 5,
) -> None:
    manifest = make_world(recon_home(), base, seed, beta, lookback)
    typer.echo(f"world {manifest.id}: {manifest.n_days} days, {len(manifest.tickers)} assets")


@world_app.command("reference")
def world_reference(lookback: int = 5) -> None:
    """Print the strategy that exploits a planted-momentum world."""
    typer.echo(reference_strategy(lookback).model_dump_json(indent=2, exclude_none=True))


def _labels(snapshot: str, seed: int) -> list[str]:
    return Anonymizer(read_manifest(recon_home(), snapshot).tickers, seed).labels


@strategy_app.command("assess")
def strategy_assess(
    path: Path,
    snapshot: Annotated[str, typer.Option()],
    run: Annotated[str, typer.Option(help="Run id the attempt is recorded under")],
    seed: int = 7,
) -> None:
    """Causality, backtest, Gatekeeper, risk checks and Arbiter; every step is recorded."""
    with (
        EvaluatorClient(recon_home(), snapshot, seed, run) as client,
        Ledger(_ledger_path()) as ledger,
    ):
        result = assess(ledger, run, client, json.loads(path.read_text()), _labels(snapshot, seed))
    typer.echo(json.dumps(result, indent=2))


@holdout_app.command("check")
def holdout_check_command(
    path: Path,
    snapshot: Annotated[str, typer.Option()],
    run: Annotated[str, typer.Option()],
    seed: int = 7,
) -> None:
    """Ask the sealed holdout for pass/fail on a strategy the Arbiter approved in this run."""
    with (
        EvaluatorClient(recon_home(), snapshot, seed, run) as client,
        Ledger(_ledger_path()) as ledger,
    ):
        try:
            answer = holdout_check(
                ledger, run, client, json.loads(path.read_text()), _labels(snapshot, seed)
            )
        except (PermissionError, EvaluatorError) as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(1) from exc
    typer.echo(json.dumps(answer, indent=2))


@holdout_app.command("exam")
def holdout_exam(
    path: Path,
    snapshot: Annotated[str, typer.Option()],
    run: Annotated[str, typer.Option()],
    seed: int = 7,
    yes: Annotated[bool, typer.Option("--yes", help="Skip the confirmation prompt")] = False,
) -> None:
    """Run the single-use final exam on the blind window."""
    if not yes:
        typer.confirm(f"The final exam for {snapshot} can be taken only once. Proceed?", abort=True)
    strategy = json.loads(path.read_text())
    with (
        EvaluatorClient(recon_home(), snapshot, seed, run) as client,
        Ledger(_ledger_path()) as ledger,
    ):
        try:
            client.call("check_causality", strategy=strategy)
            answer = client.call("final_exam", strategy=strategy)
        except EvaluatorError as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(1) from exc
        ledger.append(run, "final_exam", answer)
    typer.echo(json.dumps(answer, indent=2))


@bench_app.command("baseline")
def bench_baseline(
    snapshot: Annotated[str, typer.Option()],
    run: Annotated[str, typer.Option()],
    n: Annotated[int, typer.Option(help="Random strategies to try")] = 60,
    seed: int = 7,
    holdout: Annotated[bool, typer.Option(help="Spend holdout queries on approved ones")] = False,
) -> None:
    """Random strategies through the same checks; what agents must beat."""
    with Ledger(_ledger_path()) as ledger:
        summary = run_baseline(recon_home(), ledger, snapshot, run, seed, n, holdout)
    typer.echo(json.dumps(summary, indent=2))


@experiment_app.command("run")
def experiment_run(
    config: Annotated[Path, typer.Argument(exists=True)],
    llm_mode: Annotated[str, typer.Option("--llm-mode")] = "",
    only: Annotated[str | None, typer.Option(help="Run only this arm")] = None,
) -> None:
    """Build the worlds, then run every arm on every world; rerun to resume."""
    spec = load_experiment(config)
    home = recon_home()
    worlds = {
        w.tag: make_world(home, spec.base, w.seed, w.beta, w.lookback).id for w in spec.worlds
    }
    run_experiment(home, spec, worlds, resolve_mode(llm_mode), typer.echo, only)


@experiment_app.command("report")
def experiment_report(
    configs: Annotated[list[Path], typer.Argument(exists=True)],
    out: Annotated[Path | None, typer.Option(help="Write the markdown here")] = None,
) -> None:
    """Write the results document from the ledgers of every run in CONFIGS."""
    text = report(recon_home(), [load_experiment(c) for c in configs])
    if out is None:
        typer.echo(text)
    else:
        out.write_text(text)
        typer.echo(f"written to {out}")
