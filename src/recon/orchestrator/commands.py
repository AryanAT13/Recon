"""`recon run`: start, pause, resume, inspect, approve or reject a research run."""

from contextlib import suppress
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer
from langgraph.types import Command

from recon.agents.refs import render
from recon.config import RunSpec, load_model_config, load_run_spec, recon_home
from recon.data.manifest import read_manifest
from recon.evaluator.client import EvaluatorClient, EvaluatorError
from recon.ledger import Ledger
from recon.llm.cassette import resolve_mode
from recon.orchestrator.graph import (
    DRAFT,
    MEMO,
    RunError,
    RunState,
    compiled,
    drive,
    exclusive,
    open_services,
    running_pid,
    start_record,
    status,
    thread,
)
from recon.orchestrator.memo import addendum, rules

run_app = typer.Typer(no_args_is_help=True, help="Run the full research lifecycle.")
RunOption = Annotated[str, typer.Option("--run", help="Run id")]
ModeOption = Annotated[
    str,
    typer.Option("--llm-mode", help="live, record, replay or auto (default $RECON_LLM_MODE, auto)"),
]
NoteOption = Annotated[str, typer.Option("--note", help="Recorded with the decision")]
ENDED = {"approved", "rejected", "complete", "inconsistent", "halted"}


def _refuse(message: str) -> NoReturn:
    typer.echo(f"refused: {message}", err=True)
    raise typer.Exit(1)


def _describe(node: str, values: Any) -> str | None:
    if node == "harvest":
        return f"harvest: {len(values['brief'])} observations for the Quant"
    if node == "supervisor" and values["stop"]:
        return f"supervisor: stop ({values['stop']})"
    if node == "cycle":
        c = values["cycles"][-1]
        holdout = f", holdout {c['holdout']}" if c["holdout"] else ""
        rounds = f"{c['outcome']} after {c['attempts']} round(s)"
        return f"cycle {c['cycle']}: {c['family'] or 'no family'}, {rounds}{holdout}"
    if node == "verify":
        return "verify: " + ("every claim checked" if values["verified"] else "FAILED")
    if node == "approval":
        return f"approval: {values['decision']}"
    if node == "__interrupt__":
        return "awaiting approval: read the draft memo, then `recon run approve` or `reject`"
    return None


def _echo(node: str, values: Any) -> None:
    if (line := _describe(node, values)) is not None:
        typer.echo(line)


def _status(home: Path, run: str) -> str:
    if not (home / "ledger.db").exists():
        return "unknown"
    with Ledger(home / "ledger.db", readonly=True) as ledger, compiled(home) as graph:
        return status(ledger, graph, home, run)


def _drive(
    run: str, mode: str, payload: RunState | Command[Any] | None, resumed: bool = False
) -> None:
    home = recon_home()
    try:
        llm_mode = resolve_mode(mode)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    try:
        with (
            exclusive(home, run),
            open_services(home, run, llm_mode) as s,
            compiled(home) as graph,
        ):
            if resumed:
                s.ledger.append(run, "run_resumed", {})
            if payload is None and graph.get_state(thread(run)).created_at is None:
                payload = {}
            try:
                drive(graph, s, payload, _echo)
            except Exception as exc:
                with suppress(Exception):
                    error = {"type": type(exc).__name__, "message": str(exc)[:500]}
                    s.ledger.append(run, "run_error", error)
                typer.echo(f"stopped by {type(exc).__name__}: {exc}", err=True)
                typer.echo(f"fix the cause, then `recon run resume --run {run}`", err=True)
                raise typer.Exit(1) from exc
    except RunError as exc:
        _refuse(str(exc))
    typer.echo(f"status: {_status(home, run)}")


@run_app.command("start")
def run_start(
    config: Annotated[Path, typer.Option(exists=True, help="Run spec YAML")],
    run: RunOption,
    llm_mode: ModeOption = "",
) -> None:
    """Record the run's settings, then harvest, debate, report, verify and wait for approval."""
    spec = load_run_spec(config)
    home = recon_home()
    read_manifest(home, spec.snapshot)
    with Ledger(home / "ledger.db") as ledger:
        try:
            start_record(ledger, run, spec, load_model_config(spec.models))
        except RunError as exc:
            _refuse(str(exc))
    _drive(run, llm_mode, {})


@run_app.command("resume")
def run_resume(run: RunOption, llm_mode: ModeOption = "") -> None:
    """Continue a paused or interrupted run from its last completed step."""
    current = _status(recon_home(), run)
    if current in ENDED or current in ("unknown", "awaiting approval"):
        _refuse(f"run {run} is {current}")
    _drive(run, llm_mode, None, resumed=True)


@run_app.command("pause")
def run_pause(run: RunOption) -> None:
    """Ask a running run to stop cleanly once its current step finishes."""
    home = recon_home()
    if running_pid(home, run) is None:
        _refuse(f"run {run} is not running")
    (home / "runs" / run / "pause").touch()
    typer.echo("pause requested: the run stops after its current step")


def _decide(run: str, decision: str, note: str) -> None:
    if (current := _status(recon_home(), run)) != "awaiting approval":
        _refuse(f"run {run} is {current}, not awaiting approval")
    _drive(run, "", Command(resume={"decision": decision, "note": note}))


@run_app.command("approve")
def run_approve(run: RunOption, note: NoteOption = "") -> None:
    """Approve the verified memo. This never triggers the final exam."""
    _decide(run, "approve", note)


@run_app.command("reject")
def run_reject(run: RunOption, note: NoteOption = "") -> None:
    """Reject the memo; the run ends without publishing it."""
    _decide(run, "reject", note)


@run_app.command("status")
def run_status(run: Annotated[str | None, typer.Option("--run")] = None) -> None:
    """One run's progress, or every run's status."""
    home = recon_home()
    if not (home / "ledger.db").exists():
        typer.echo("no runs yet")
        return
    with Ledger(home / "ledger.db", readonly=True) as ledger, compiled(home) as graph:
        if run is None:
            for event in ledger.events(kind="run_started"):
                typer.echo(f"{event.run_id:24} {status(ledger, graph, home, event.run_id)}")
            return
        start = ledger.find(f"{run}/start")
        if start is None:
            _refuse(f"no run named {run!r}")
        spec = RunSpec.model_validate(start.payload["spec"])
        b = spec.budgets
        cycles = [e.payload for e in ledger.events(run, "cycle_end")]
        stopped = ledger.find(f"{run}/stopped")
        typer.echo(f"run {run}: {status(ledger, graph, home, run)}")
        typer.echo(f"snapshot {spec.snapshot}, autonomy {spec.autonomy}")
        typer.echo(
            f"cycles {len(cycles)}/{b.max_cycles}, "
            f"strategies {sum(c['attempts'] for c in cycles)}/{b.max_strategies}, "
            f"holdout passes {sum(c['holdout'] == 'pass' for c in cycles)}/{b.promote_target}, "
            f"model calls {sum(1 for _ in ledger.events(run, 'model_call'))}"
        )
        if nxt := graph.get_state(thread(run)).next:
            typer.echo(f"next step: {', '.join(nxt)}")
        if stopped is not None:
            typer.echo(f"stopped because: {stopped.payload['reason']}")
        for name in (MEMO, DRAFT):
            if (path := home / "runs" / run / name).exists():
                typer.echo(f"memo: {path}")
                break


@run_app.command("inspect")
def run_inspect(run: RunOption) -> None:
    """Every cycle with its rounds, objections and decisions, then the verification result."""
    with Ledger(recon_home() / "ledger.db", readonly=True) as ledger:
        described = rules(ledger, run)
        for c in (e.payload for e in ledger.events(run, "cycle_end")):
            holdout = f", holdout {c['holdout']}" if c["holdout"] else ""
            typer.echo(
                f"\ncycle {c['cycle']}: {c['family'] or 'no family'}, {c['outcome']}{holdout}, "
                f"{c['calls']} live model calls"
            )
            for r in range(1, c["attempts"] + 1):
                event = ledger.find(f"{run}/c{c['cycle']}/r{r}/assessment")
                if event is None:
                    continue
                a = event.payload
                gate = "passed" if a["gate"]["passed"] else "; ".join(a["gate"]["reasons"])
                typer.echo(f"  round {r}: {described[a['key']]}")
                typer.echo(f"    gate: {gate}")
                for o in a["objections"]:
                    message = render(o["message"], ledger)
                    typer.echo(f"    [{o['source']}] {o['code']} ({o['severity']}): {message}")
                typer.echo(f"    decision: {a['decision']['action']} ({a['decision']['reason']})")
            typer.echo(f"  lesson: {c['lesson']}")
        if (check := ledger.find(f"{run}/verify")) is not None:
            v = check.payload
            typer.echo(
                f"\nverification: {'ok' if v['ok'] else 'FAILED'}, {v['placeholders']} figures "
                f"and {v['comparisons']} comparisons checked"
            )
            for problem in v["problems"]:
                typer.echo(f"  - {problem}")


@run_app.command("final-exam")
def run_final_exam(
    run: RunOption,
    key: Annotated[str, typer.Option("--key", help="Strategy key from the memo")],
    yes: Annotated[bool, typer.Option("--yes", help="Skip the confirmation prompt")] = False,
) -> None:
    """The single-use blind-window exam, for a holdout-passing strategy of an approved run."""
    home = recon_home()
    if (current := _status(home, run)) != "approved":
        _refuse(f"the final exam needs a run a human approved; run {run} is {current}")
    with Ledger(home / "ledger.db") as ledger:
        cycles = [e.payload for e in ledger.events(run, "cycle_end")]
        passed = {c["key"] for c in cycles if c["holdout"] == "pass"}
        if key not in passed:
            _refuse(f"strategy {key} did not pass the holdout in run {run}")
        start = ledger.find(f"{run}/start")
        if start is None:
            _refuse(f"no run named {run!r}")
        spec = RunSpec.model_validate(start.payload["spec"])
        if not yes:
            prompt = f"The final exam for {spec.snapshot} can be taken only once. Proceed?"
            typer.confirm(prompt, abort=True)
        strategy = next(
            e.payload["strategy"] for e in ledger.events(run, "attempt") if e.payload["key"] == key
        )
        with EvaluatorClient(home, spec.snapshot, spec.seed, run) as client:
            try:
                if not client.call("check_causality", strategy=strategy)["passed"]:
                    _refuse("the strategy failed the causality check")
                answer = client.call("final_exam", strategy=strategy)
            except EvaluatorError as exc:
                _refuse(str(exc))
        event = ledger.append(run, "final_exam", {"key": key, **answer}, key=f"{run}/final_exam")
        text = addendum(ledger, run, event.seq, key)
    path = home / "runs" / run / "addendum.md"
    path.write_text(text)
    typer.echo(text)
    typer.echo(f"written to {path}")
