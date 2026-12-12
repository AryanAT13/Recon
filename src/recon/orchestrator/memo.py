"""Memo assembly, the Claim Verifier, and the end-of-run consistency check."""

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from recon.agents.refs import (
    RefError,
    any_digits,
    check_placeholders,
    cmp,
    placeholders,
    ref,
    render,
    resolve,
    rule,
    unbound_statistics,
)
from recon.agents.reporter import MemoDraft
from recon.config import Budgets
from recon.ledger import Ledger, LedgerCorrupted

# fields only the evaluator's vault may hold; finding one in the ledger means a leak
SEALED_FIELDS = frozenset({"holdout_edge", "dev_edge", "noise", "bar"})
CODE_SPAN = re.compile(r"`[^`]*`")
CAVEATS = (
    "The blind window stays sealed until the separate, single-use final exam.",
    "This is a research record, not investment advice.",
)
EXAM_NOTE = (
    "This exam was taken once, after a human approved the memo, and was not used to choose or "
    "tune anything."
)


@dataclass(frozen=True)
class Block:
    """A piece of the memo; `strict` marks Reporter prose, which may not contain a digit."""

    text: str
    strict: bool = False


@dataclass(frozen=True)
class Verified:
    text: str
    problems: list[str]
    placeholders: int
    comparisons: int


def rules(ledger: Ledger, run_id: str) -> dict[str, str]:
    return {e.payload["key"]: e.payload["description"] for e in ledger.events(run_id, "attempt")}


def reliability_facts(ledger: Ledger, run_id: str) -> dict[str, Any]:
    calls = [e.payload for e in ledger.events(run_id, "model_call")]
    outputs = [e.payload for e in ledger.events(run_id, "agent_output")]
    return {
        "calls": len(calls),
        "live": sum(c["source"] == "live" for c in calls),
        "cassette": sum(c["source"] == "cassette" for c in calls),
        "valid_calls": sum(c["valid"] for c in calls),
        "failovers": sum(c["failover"] for c in calls),
        "outputs": len(outputs),
        "first_try": sum(o["first_try_valid"] for o in outputs),
        "repaired": sum(not o["fallback"] and not o["first_try_valid"] for o in outputs),
        "fallbacks": sum(o["fallback"] for o in outputs),
        "fallbacks_by_role": dict(Counter(o["role"] for o in outputs if o["fallback"])),
    }


def _cite(ledger: Ledger, seq: int, path: str) -> str:
    try:
        resolve(ledger, f"{seq}:{path}")
    except RefError:
        return "n/a"
    return ref(seq, path)


def _versus(ledger: Ledger, seq: int, left: str, right: str) -> str:
    try:
        a, b = resolve(ledger, f"{seq}:{left}"), resolve(ledger, f"{seq}:{right}")
    except RefError:
        return ""
    if a == b:
        return " (level)"
    return f" ({cmp(f'{seq}:{left}', 'gt' if a > b else 'lt', f'{seq}:{right}')})"


def _answers(ledger: Ledger, step: str) -> tuple[dict[str, str], int | None]:
    """The Quant's replies to objections, from the revision that followed them."""
    event = ledger.find(f"{step}/quant")
    if event is None or event.payload["output"]["action"] != "propose":
        return {}, None
    responses = event.payload["output"]["responses"]
    return {r["code"]: r["response"] for r in responses}, event.seq


def _card(ledger: Ledger, run_id: str, cycle: Mapping[str, Any]) -> str:
    n, key, last = cycle["cycle"], cycle["key"], cycle["attempts"]
    step = f"{run_id}/c{n}"
    attempt, backtest, assessment = (
        ledger.find(f"{step}/r{last}/{name}") for name in ("attempt", "backtest", "assessment")
    )
    assert attempt and backtest and assessment, f"cycle {n} is missing its final round"
    b, a = backtest.seq, assessment.seq
    basket = attempt.payload["strategy"].get("basket", "all")
    years = len(backtest.payload["result"]["yearly"])

    def v(path: str) -> str:
        return _cite(ledger, b, f"result.{path}")

    lines = [
        f"### Candidate `{key}` (cycle {n}, {cycle['family']})",
        f"- Rule: {rule(key)}",
        f"- Stocks traded: {'every asset' if basket == 'all' else ', '.join(basket)}",
        f"- Development window: Sharpe {v('metrics.sharpe')} against buy-and-hold "
        f"{v('benchmark.sharpe')}"
        f"{_versus(ledger, b, 'result.metrics.sharpe', 'result.benchmark.sharpe')}; "
        f"annual return {v('metrics.ann_return')}; worst drawdown {v('metrics.max_drawdown')}; "
        f"{v('trades.count')} trades",
        f"- Stability: share of positive years {v('share_positive_years')}; Sharpe by year "
        + ", ".join(v(f"yearly.{i}.sharpe") for i in range(years)),
        f"- Cost sensitivity: Sharpe {v('cost_sensitivity.2x')} at double costs, "
        f"{v('cost_sensitivity.3x')} at triple costs",
        f"- Luck tests: deflated Sharpe confidence "
        f"{_cite(ledger, a, 'gate.deflated_sharpe.probability')}, reality-check p-value "
        f"{_cite(ledger, a, 'gate.reality_check.p_value')}",
        f"- Holdout: {str(cycle['holdout']).upper()}",
        "- Objections faced, and how the Quant answered:",
    ]
    for r in range(1, last + 1):
        objections = ledger.find(f"{step}/r{r}/assessment")
        assert objections is not None
        answers, seq = _answers(ledger, f"{step}/r{r + 1}")
        for o in objections.payload["objections"]:
            message = o["message"].rstrip(". ")
            line = f"  - round {r}, {o['source']} {o['code']} ({o['severity']}): {message}."
            answer = answers.get(o["code"])
            if r == last:
                line += " Accepted as a caveat."
            elif answer and not unbound_statistics(answer):
                line += f" Quant: {answer}"
            elif answer:
                line += f" Quant's answer quotes unbound figures; see ledger event {seq}."
            lines.append(line)
        if not objections.payload["objections"]:
            lines.append(f"  - round {r}: none")
    return "\n".join(lines)


def build_memo(
    ledger: Ledger,
    run_id: str,
    snapshot: str,
    stop: str,
    cycles: Sequence[Mapping[str, Any]],
    draft: MemoDraft,
    reliability_seq: int,
) -> list[Block]:
    notes = {c.key: c.narrative for c in draft.candidates}
    approved = [c for c in cycles if c["outcome"] == "approved"]
    blocks = [
        Block(f"# Research memo: run `{run_id}`"),
        Block(f"Snapshot `{snapshot}`. The run stopped because: {stop}."),
        Block("## Summary"),
        Block(draft.summary, strict=True),
        Block("## Candidate strategies"),
    ]
    if not approved:
        blocks.append(Block("No strategy was approved in debate."))
    for c in approved:
        blocks.append(Block(_card(ledger, run_id, c)))
        if c["key"] in notes:
            blocks.append(Block(notes[c["key"]], strict=True))
    lessons = [f"- {c['lesson']}" for c in cycles if c["outcome"] != "approved"]
    blocks += [Block("## Rejected hypotheses"), Block(draft.rejected, strict=True)]
    blocks += [Block("\n".join(lessons))] if lessons else []
    blocks.append(Block("## Risks and caveats"))
    if draft.risks:
        blocks.append(Block("\n".join(f"- {risk}" for risk in draft.risks), strict=True))
    blocks.append(Block("\n".join(f"- {caveat}" for caveat in CAVEATS)))
    r = reliability_seq
    by_role = ledger.event(r).payload["fallbacks_by_role"]
    blocks += [
        Block("## Reliability"),
        Block(
            "\n".join(
                [
                    f"- Model calls: {ref(r, 'calls')} ({ref(r, 'live')} live, "
                    f"{ref(r, 'cassette')} replayed), {ref(r, 'valid_calls')} valid",
                    f"- Agent outputs: {ref(r, 'outputs')}; valid first time "
                    f"{ref(r, 'first_try')}, after repair {ref(r, 'repaired')}, from a fallback "
                    f"{ref(r, 'fallbacks')}",
                    f"- Failovers to the backup model: {ref(r, 'failovers')}",
                    *(
                        f"- Fallbacks for {role}: {ref(r, f'fallbacks_by_role.{role}')}"
                        for role in sorted(by_role)
                    ),
                ]
            )
        ),
    ]
    return blocks


def verify_claims(blocks: Sequence[Block], ledger: Ledger, run_id: str) -> Verified:
    """Every placeholder must resolve inside this run and every comparison must hold."""
    allowed = {e.seq for e in ledger.events(run_id)}
    known = rules(ledger, run_id)
    problems: list[str] = []
    found = [p for b in blocks for p in placeholders(b.text)]
    for block in blocks:
        issues = check_placeholders(block.text, ledger, allowed, known)
        prose = block.text if block.strict else CODE_SPAN.sub("", block.text)
        issues += any_digits(prose) if block.strict else unbound_statistics(prose)
        problems += [f"{block.text[:50]!r}: {issue}" for issue in issues]
    shown = (b.text if problems else render(b.text, ledger, known) for b in blocks)
    comparisons = sum(kind == "cmp" for kind, _ in found)
    return Verified("\n\n".join(shown) + "\n", problems, len(found), comparisons)


def _keys(node: Any) -> set[str]:
    if isinstance(node, dict):
        return set(node) | {k for v in node.values() for k in _keys(v)}
    if isinstance(node, list):
        return {k for v in node for k in _keys(v)}
    return set()


def consistency(ledger: Ledger, run_id: str, budgets: Budgets) -> list[str]:
    problems = []
    try:
        ledger.verify()
    except LedgerCorrupted as exc:
        problems.append(str(exc))
    judged = {e.payload["key"] for e in ledger.events(run_id, "assessment")}
    if unjudged := {e.payload["key"] for e in ledger.events(run_id, "attempt")} - judged:
        problems.append(f"strategies without a final verdict: {sorted(unjudged)}")
    cycles = [e.payload for e in ledger.events(run_id, "cycle_end")]
    if len(cycles) > budgets.max_cycles:
        problems.append(f"{len(cycles)} cycles exceed the budget of {budgets.max_cycles}")
    if (used := sum(c["attempts"] for c in cycles)) > budgets.max_strategies:
        problems.append(f"{used} strategies exceed the budget of {budgets.max_strategies}")
    over = [c["cycle"] for c in cycles if c["calls"] > budgets.max_model_calls_per_cycle]
    if over:
        problems.append(f"cycles {over} exceeded the model-call budget")
    if sealed := [e.seq for e in ledger.events(run_id) if SEALED_FIELDS & _keys(e.payload)]:
        problems.append(f"sealed holdout figures appear in events {sealed}")
    return problems


def addendum(ledger: Ledger, run_id: str, exam_seq: int, key: str) -> str:
    """Fixed template for the final exam; its figures come only from the recorded answer."""
    e = exam_seq

    def v(path: str) -> str:
        return _cite(ledger, e, path)

    parts = [
        f"# Final exam addendum: run `{run_id}`",
        f"Strategy `{key}`: {rule(key)}",
        f"Blind window of {v('days')} trading days: Sharpe {v('metrics.sharpe')} against "
        f"buy-and-hold {v('benchmark.sharpe')}; annual return {v('metrics.ann_return')}; "
        f"worst drawdown {v('metrics.max_drawdown')}.",
        ledger.event(e).payload["caveat"],
        EXAM_NOTE,
    ]
    claims = verify_claims([Block(p) for p in parts], ledger, run_id)
    if claims.problems:
        raise ValueError(f"addendum failed verification: {claims.problems}")
    return claims.text
