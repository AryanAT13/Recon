"""`recon models` and `recon agents` commands."""

import json
import os
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, get_args

import typer

from recon.agents import harvester, reporter
from recon.agents.base import AgentContext
from recon.agents.debate import run_cycle
from recon.agents.quant import QuantInput
from recon.agents.refs import render
from recon.anonymize import Anonymizer, LeakLint
from recon.config import FAMILIES, Brief, load_model_config, recon_home
from recon.data.manifest import read_manifest
from recon.evaluator.client import EvaluatorClient
from recon.ledger import Ledger
from recon.llm.cassette import Cassette, Mode
from recon.llm.router import Meter, ModelRouter, ModelUnavailable

models_app = typer.Typer(no_args_is_help=True, help="Check configured model profiles.")
agents_app = typer.Typer(no_args_is_help=True, help="Run single agent steps.")

ModelsOption = Annotated[Path, typer.Option("--models", help="Model profiles YAML")]
ModeOption = Annotated[
    str,
    typer.Option("--llm-mode", help=f"One of {get_args(Mode)}; default $RECON_LLM_MODE or auto"),
]
SnapshotOption = Annotated[str, typer.Option("--snapshot")]
RunOption = Annotated[str, typer.Option("--run")]
DEFAULT_MODELS = Path("configs/models.yaml")


@models_app.command("check")
def models_check(models: ModelsOption = DEFAULT_MODELS) -> None:
    """One tiny live call per profile, to confirm credentials and model names."""
    config = load_model_config(models)
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    failed = False
    for name, profile in config.profiles.items():
        retry = config.retry.model_copy(update={"max_attempts": 1})
        single = config.model_copy(update={"primary": name, "backup": None, "retry": retry})
        router = ModelRouter(single, Cassette(None, "live"))
        try:
            reply = router.generate("Reply with JSON only.", 'Reply with {"ok": true}.', schema)
            typer.echo(
                f"ok      {name:14} {profile.model}  {reply.latency_s}s  {reply.text.strip()}"
            )
        except ModelUnavailable as exc:
            failed = True
            typer.echo(f"FAILED  {name:14} {profile.model}  {exc}")
    raise typer.Exit(1 if failed else 0)


@contextmanager
def _session(
    snapshot: str, run: str, seed: int, mode: str, models: Path
) -> Iterator[tuple[AgentContext, EvaluatorClient]]:
    home = recon_home()
    mode = mode or os.environ.get("RECON_LLM_MODE", "auto")
    if mode not in get_args(Mode):
        raise typer.BadParameter(f"--llm-mode must be one of {get_args(Mode)}")
    config = load_model_config(models)
    cassette = Cassette(home / "cassettes" / run, mode)  # type: ignore[arg-type]
    router = ModelRouter(config, cassette, Meter(max_calls=40))
    lint = LeakLint(read_manifest(home, snapshot).universe)
    with Ledger(home / "ledger.db") as ledger, EvaluatorClient(home, snapshot, seed, run) as client:
        yield AgentContext(ledger, run, router, lint, config.max_repairs), client
        _summary(ledger, run)


def _summary(ledger: Ledger, run: str) -> None:
    calls = [e.payload for e in ledger.events(run, "model_call")]
    outputs = [e.payload for e in ledger.events(run, "agent_output")]
    sources = Counter(c["source"] for c in calls)
    fallbacks = [f"{o['role']} ({o['reason']})" for o in outputs if o["fallback"]]
    typer.echo(
        f"\nmodel calls so far in run {run}: {dict(sources)}, "
        f"valid {sum(c['valid'] for c in calls)}/{len(calls)}, "
        f"first-try valid {sum(o['first_try_valid'] for o in outputs)}/{len(outputs)} outputs"
    )
    typer.echo(f"fallbacks: {fallbacks or 'none'}")


def _harvest(ctx: AgentContext, client: EvaluatorClient) -> harvester.HarvestBrief:
    calls = harvester.gather(ctx.ledger, ctx.run_id, client)
    outcome = harvester.harvest(ctx, calls, Brief())
    typer.echo(
        f"Harvester ({'FALLBACK: ' + str(outcome.reason) if outcome.fallback else 'model'}):"
    )
    for obs in outcome.value.observations:
        typer.echo(f"- {render(obs.text, ctx.ledger)}  [cites {obs.cites}]")
    return outcome.value


@agents_app.command("harvest")
def agents_harvest(
    snapshot: SnapshotOption,
    run: RunOption,
    seed: int = 7,
    llm_mode: ModeOption = "",
    models: ModelsOption = DEFAULT_MODELS,
) -> None:
    """Run the statistics tools and have the Harvester write a cited brief."""
    with _session(snapshot, run, seed, llm_mode, models) as (ctx, client):
        _harvest(ctx, client)


@agents_app.command("cycle")
def agents_cycle(
    snapshot: SnapshotOption,
    run: RunOption,
    seed: int = 7,
    rounds: int = 3,
    llm_mode: ModeOption = "",
    models: ModelsOption = DEFAULT_MODELS,
) -> None:
    """Harvest if needed, then one debate cycle: Quant, checks, Risk Manager, Arbiter."""
    labels = Anonymizer(read_manifest(recon_home(), snapshot).tickers, seed).labels
    with _session(snapshot, run, seed, llm_mode, models) as (ctx, client):
        harvests = [
            e for e in ctx.ledger.events(run, "agent_output") if e.payload["role"] == "harvester"
        ]
        if harvests:
            brief = harvester.HarvestBrief.model_validate(harvests[-1].payload["output"])
        else:
            brief = _harvest(ctx, client)
        base = QuantInput(
            labels=labels,
            allowed=FAMILIES,
            resting=(),
            brief=[render(o.text, ctx.ledger) for o in brief.observations],
        )
        evidence = sorted({c for o in brief.observations for c in o.cites})
        result = run_cycle(ctx, client, base, rounds, evidence)
        for a in result.rounds:
            attempt = next(
                e for e in ctx.ledger.events(run, "attempt") if e.payload["key"] == a["key"]
            )
            typer.echo(f"\nround: {attempt.payload['description']}")
            typer.echo(f"  gate: {'passed' if a['gate']['passed'] else a['gate']['reasons']}")
            for o in a["objections"]:
                message = render(o["message"], ctx.ledger)
                typer.echo(f"  objection [{o['source']}] {o['code']} ({o['severity']}): {message}")
            typer.echo(f"  decision: {a['decision']['action']} ({a['decision']['reason']})")
        typer.echo(f"\ncycle outcome: {result.outcome}")


@agents_app.command("report")
def agents_report(
    snapshot: SnapshotOption,
    run: RunOption,
    seed: int = 7,
    llm_mode: ModeOption = "",
    models: ModelsOption = DEFAULT_MODELS,
) -> None:
    """Draft the memo for a run; figures are filled from the ledger for display."""
    with _session(snapshot, run, seed, llm_mode, models) as (ctx, _):
        facts = reporter.report_facts(ctx.ledger, run)
        outcome = reporter.report(ctx, facts)
        rules = {
            e.payload["key"]: e.payload["description"] for e in ctx.ledger.events(run, "attempt")
        }
        draft = outcome.value
        typer.echo(
            f"Reporter ({'FALLBACK: ' + str(outcome.reason) if outcome.fallback else 'model'})"
        )
        typer.echo(f"\nSUMMARY\n{render(draft.summary, ctx.ledger, rules)}")
        for c in draft.candidates:
            typer.echo(f"\nCANDIDATE {c.key}\n{render(c.narrative, ctx.ledger, rules)}")
        typer.echo(f"\nWHAT DID NOT WORK\n{render(draft.rejected, ctx.ledger, rules)}")
        typer.echo("\nRISKS\n" + "\n".join(f"- {render(r, ctx.ledger)}" for r in draft.risks))
        typer.echo(
            f"\nraw draft (placeholders intact):\n{json.dumps(draft.model_dump(), indent=2)}"
        )
