"""One bounded debate cycle: Quant proposes, code judges, Risk Manager attacks, Arbiter rules."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from recon.agents import quant, risk_manager
from recon.agents.base import AgentContext
from recon.evaluator.client import EvaluatorClient
from recon.judge.arbiter import is_stalled
from recon.judge.assess import Reviewer, assess
from recon.judge.risk import Objection
from recon.strategy.compiler import Compiled


class PlatformError(Exception):
    """A strategy the compiler accepted failed the causality check: stop, don't report."""


@dataclass(frozen=True)
class CycleResult:
    """`declined`: no proposal at all; `withdrawn`: the Quant gave up while revising."""

    outcome: str
    rounds: list[dict[str, Any]]
    family: str | None = None
    strategy: dict[str, Any] | None = None


def results_line(result: dict[str, Any]) -> str:
    m, b = result["metrics"], result["benchmark"]
    return (
        f"Sharpe {m['sharpe']} vs buy-and-hold {b['sharpe']}, max drawdown {m['max_drawdown']}, "
        f"{result['trades']['count']} trades, positive years {result['share_positive_years']}, "
        f"Sharpe at 3x costs {result['cost_sensitivity']['3x']}"
    )


def _reviewer(
    ctx: AgentContext,
    thesis: str,
    round_number: int,
    evidence: Sequence[int],
    step: str | None,
) -> Reviewer:
    def review(
        c: Compiled, seq: int, gate: dict[str, Any], auto: list[Objection]
    ) -> tuple[list[Objection], bool]:
        found, veto, _ = risk_manager.review(
            ctx, c, thesis, seq, gate, auto, round_number, evidence, step
        )
        return found, veto

    return review


def run_cycle(
    ctx: AgentContext,
    client: EvaluatorClient,
    base: quant.QuantInput,
    max_rounds: int,
    evidence: Sequence[int] = (),
    step: str | None = None,
    risk_review: str = "model",
) -> CycleResult:
    """With a `step`, each round is keyed `{step}/r{n}`, so a repeated cycle reuses its records."""
    previous: quant.Previous | None = None
    tried: list[tuple[str, str]] = []
    rounds: list[dict[str, Any]] = []
    family: str | None = None
    for round_number in range(1, max_rounds + 1):
        round_step = None if step is None else f"{step}/r{round_number}"
        inp = replace(base, round_number=round_number, previous=previous)
        proposal = quant.propose(ctx, inp, round_step).value
        if proposal.action == "decline":
            return CycleResult("withdrawn" if rounds else "declined", rounds, family)
        compiled = quant.proposal_compiles(proposal, base.labels)
        family = compiled.strategy.family
        stalled = is_stalled(compiled.fingerprint, compiled.skeleton, tried)
        tried.append((compiled.fingerprint, compiled.skeleton))

        raw = compiled.strategy.model_dump(mode="json", exclude_none=True)
        reviewer = _reviewer(ctx, proposal.thesis, round_number, evidence, round_step)
        assessment = assess(
            ctx.ledger,
            ctx.run_id,
            client,
            raw,
            base.labels,
            round_number=round_number,
            max_rounds=max_rounds,
            stalled=stalled,
            reviewer=reviewer if risk_review == "model" and not stalled else None,
            step=round_step,
            automatic=risk_review != "off",
        )
        if assessment["decision"] is None:
            raise PlatformError(f"strategy {compiled.fingerprint} failed the causality check")
        rounds.append(assessment)
        action = assessment["decision"]["action"]
        if action != "revise":
            outcome = "approved" if action == "approve" else "ended"
            return CycleResult(outcome, rounds, family, raw)
        backtest = ctx.ledger.event(assessment["backtest_ref"]).payload["result"]
        previous = quant.Previous(
            compiled=compiled,
            thesis=proposal.thesis,
            results=results_line(backtest),
            gate_reasons=assessment["gate"]["reasons"],
            objections=[Objection.model_validate(o) for o in assessment["objections"]],
        )
    return CycleResult("ended", rounds, family)
