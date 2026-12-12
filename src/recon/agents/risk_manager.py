"""Risk Manager agent: judgement objections on top of the locked automatic ones, plus veto."""

import re
from collections.abc import Sequence
from typing import Any

from pydantic import Field

from recon.agents.base import AgentContext, Outcome, load_prompt, run_structured
from recon.agents.refs import check_placeholders, facts, unbound_statistics
from recon.config import Frozen
from recon.judge.risk import Objection, Severity
from recon.strategy.compiler import Compiled

PROMPT = load_prompt("risk_manager")
HIDDEN = ("daily_returns", "benchmark_returns")
CODE = re.compile(r"^[a-z][a-z_]{2,39}$")


class JudgementObjection(Frozen):
    code: str
    severity: Severity
    message: str = Field(min_length=10, max_length=400)
    evidence_ref: int


class RiskReview(Frozen):
    objections: list[JudgementObjection] = Field(default=[], max_length=4)
    veto: bool = False
    veto_reason: str | None = Field(None, max_length=400)


def check(
    review: RiskReview,
    ctx: AgentContext,
    allowed: set[int],
    automatic: Sequence[Objection],
) -> list[str]:
    errors = []
    taken = {o.code for o in automatic}
    for i, o in enumerate(review.objections):
        where = f"objections.{i}"
        if not CODE.match(o.code):
            errors.append(f"{where}.code: use a short snake_case code without digits")
        if o.code in taken:
            errors.append(f"{where}.code: {o.code} was already raised automatically")
        if o.evidence_ref not in allowed:
            errors.append(f"{where}.evidence_ref: must be one of {sorted(allowed)}")
        errors += [
            f"{where}.message: {e}" for e in check_placeholders(o.message, ctx.ledger, allowed)
        ]
        errors += [f"{where}.message: {e}" for e in unbound_statistics(o.message)]
    if review.veto:
        if not review.veto_reason:
            errors.append("veto_reason: explain the veto")
        else:
            errors += [f"veto_reason: {e}" for e in unbound_statistics(review.veto_reason)]
    return errors


def review(
    ctx: AgentContext,
    compiled: Compiled,
    thesis: str,
    backtest_seq: int,
    gate: dict[str, Any],
    automatic: Sequence[Objection],
    round_number: int,
    evidence: Sequence[int] = (),
    step: str | None = None,
) -> tuple[list[Objection], bool, Outcome[RiskReview]]:
    """Returns the judgement objections, the veto and the recorded outcome."""
    payload = ctx.ledger.event(backtest_seq).payload
    shown = {"result": {k: v for k, v in payload["result"].items() if k not in HIDDEN}}
    fields = {
        "round": str(round_number),
        "strategy": compiled.description,
        "thesis": thesis,
        "backtest": str(backtest_seq),
        "results": "\n".join(facts(backtest_seq, shown)),
        "gate": "passed" if gate["passed"] else "failed: " + "; ".join(gate["reasons"]),
        "automatic": "\n".join(f"- {o.code} ({o.severity}): {o.message}" for o in automatic)
        or "- none",
    }
    allowed = {backtest_seq, *evidence}
    outcome = run_structured(
        ctx,
        "risk_manager",
        PROMPT,
        fields,
        RiskReview,
        lambda r: check(r, ctx, allowed, automatic),
        RiskReview,
        step,
    )
    objections = [
        Objection(
            code=o.code,
            severity=o.severity,
            message=o.message,
            source="judgement",
            evidence_ref=o.evidence_ref,
        )
        for o in outcome.value.objections
    ]
    return objections, outcome.value.veto, outcome
