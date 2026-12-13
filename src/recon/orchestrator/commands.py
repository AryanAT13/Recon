"""`recon run`: start, pause, resume, inspect, approve or reject a research run."""

from contextlib import suppress
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer
from langgraph.types import Command
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from recon.agents.refs import render
from recon.config import RunSpec, load_model_config, load_run_spec, recon_home
from recon.data.manifest import read_manifest
from recon.evaluator.client import EvaluatorClient, EvaluatorError
from recon.ledger import Ledger
from recon.llm.cassette import resolve_mode
from recon.orchestrator import progress
from recon.orchestrator.graph import (
    DRAFT,
    MEMO,
    RunError,
    RunState,
    compiled,
    drive,
    exclusive,
    open_services,
    start_record,
    thread,
)
from recon.orchestrator.memo import addendum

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
    with Ledger(home / "ledger.db", readonly=True) as ledger:
        return progress.run_status(ledger, home, run)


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
            state = graph.get_state(thread(run))
            if payload is None and state.created_at is None:
                payload = {}
            if isinstance(payload, Command) and not state.interrupts:
                # a crash between asking for approval and pausing: reach the pause again first
                drive(graph, s, None)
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
    if progress.running_pid(home, run) is None:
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
    home, console = recon_home(), Console()
    if not (home / "ledger.db").exists():
        typer.echo("no runs yet")
        return
    with Ledger(home / "ledger.db", readonly=True) as ledger:
        if run is None:
            table = Table("run", "kind", "status", "attempts", "approved", "holdout passes")
            for r in progress.runs(ledger, home):
                cells = (r["kind"], r["status"] or "-", r["attempts"], r["approved"])
                table.add_row(r["run"], *map(str, cells), str(r["holdout_passes"]))
            console.print(table)
            return
        s = progress.summary(ledger, home, run)
        if s is None:
            _refuse(f"no run named {run!r}")
        b = s.spec.budgets
        table = Table(title=f"run {run}", show_header=False)
        table.add_row("status", f"[bold]{s.status}[/bold]")
        table.add_row("snapshot", f"{s.spec.snapshot} ({s.spec.autonomy})")
        table.add_row("cycles", f"{len(s.cycles)}/{b.max_cycles}")
        table.add_row("strategies", f"{s.strategies}/{b.max_strategies}")
        table.add_row("holdout passes", f"{s.holdout_passes}/{b.promote_target}")
        table.add_row("model calls", ", ".join(f"{n} {k}" for k, n in s.calls.items()) or "0")
        with compiled(home) as graph:
            if nxt := graph.get_state(thread(run)).next:
                table.add_row("next step", ", ".join(nxt))
        if s.stop is not None:
            table.add_row("stopped because", s.stop)
        if s.verification is not None:
            v = s.verification
            table.add_row("verification", "ok" if v["ok"] else f"FAILED: {v['problems']}")
        for name in (MEMO, DRAFT):
            if (path := home / "runs" / run / name).exists():
                table.add_row("memo", str(path))
                break
        console.print(table)


def _objection(o: dict[str, Any], ledger: Ledger) -> str:
    author = "model" if o["source"] == "judgement" else "code"
    message = escape(render(o["message"], ledger))
    return f"[bold]{o['code']}[/bold] ({o['severity']}, {author}): {message}"


@run_app.command("inspect")
def run_inspect(run: RunOption) -> None:
    """Every cycle with its rounds, objections and decisions; model-written text is marked."""
    console = Console()
    with Ledger(recon_home() / "ledger.db", readonly=True) as ledger:
        for c in progress.debate(ledger, run):
            end = c.end or {}
            title = f"cycle {c.number}: {end.get('family') or 'in progress'}"
            if end:
                holdout = f", holdout {end['holdout']}" if end["holdout"] else ""
                title += f", {end['outcome']}{holdout}"
            table = Table("round", "proposal", "gate", "objections", "decision", title=title)
            for r in c.rounds:
                q = r.quant["output"]
                proposal = f"[italic](model)[/italic] {escape(q['thesis'])}"
                if r.attempt is not None:
                    proposal += f"\n[dim]{escape(r.attempt.payload['description'])}[/dim]"
                gate, objections, decision = "-", "-", str(q["action"])
                if r.assessment is not None:
                    a = r.assessment.payload
                    gate = "passed" if a["gate"]["passed"] else "\n".join(a["gate"]["reasons"])
                    found = [_objection(o, ledger) for o in a["objections"]]
                    objections = "\n".join(found) or "none"
                    decision = f"{a['decision']['action']}: {a['decision']['reason']}"
                table.add_row(str(r.number), proposal, escape(gate), objections, escape(decision))
            console.print(table)
            if end:
                console.print(f"lesson: {escape(end['lesson'])}\n")
        if (check := ledger.find(f"{run}/verify")) is not None:
            v = check.payload
            console.print(
                f"verification: {'ok' if v['ok'] else 'FAILED'}, {v['placeholders']} figures "
                f"and {v['comparisons']} comparisons checked"
            )
            for problem in v["problems"]:
                console.print(f"  - {escape(problem)}")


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
