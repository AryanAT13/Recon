"""Reporter: words the memo. It may not type a single digit; code fills every figure."""

from collections import Counter
from contextlib import suppress
from typing import Any

from pydantic import Field

from recon.agents.base import AgentContext, Outcome, load_prompt, run_structured
from recon.agents.refs import (
    RefError,
    any_digits,
    check_placeholders,
    cmp,
    placeholders,
    ref,
    resolve,
    rule,
)
from recon.config import Frozen
from recon.ledger import Ledger

PROMPT = load_prompt("reporter")
METRICS = (
    "result.metrics.sharpe",
    "result.benchmark.sharpe",
    "result.metrics.ann_return",
    "result.metrics.max_drawdown",
    "result.trades.count",
    "result.share_positive_years",
    "result.cost_sensitivity.3x",
    "result.concentration.top3_gain_share",
)


class CandidateNote(Frozen):
    key: str
    narrative: str = Field(min_length=10, max_length=1200)


class MemoDraft(Frozen):
    summary: str = Field(min_length=20, max_length=1500)
    candidates: list[CandidateNote] = []
    rejected: str = Field(min_length=10, max_length=1200)
    risks: list[str] = Field(default=[], max_length=6)


def report_facts(ledger: Ledger, run_id: str) -> int:
    """Records the run's countable facts as one event the memo can cite; returns its number."""
    assessments = [e.payload for e in ledger.events(run_id, "assessment")]
    verdicts = {
        e.payload["key"]: e.payload["verdict"] for e in ledger.events(run_id, "holdout_verdict")
    }
    failures: Counter[str] = Counter()
    for a in assessments:
        failures.update(c["name"] for c in a["gate"]["checks"] if not c["passed"])
        failures["luck_deflated_sharpe"] += a["gate"]["deflated_sharpe"]["probability"] < 0.95
        failures["luck_reality_check"] += a["gate"]["reality_check"]["p_value"] > 0.05
        failures.update(f"objection_{o['code']}" for o in a["objections"])
    candidates = {}
    backtests = {e.payload["key"]: e.seq for e in ledger.events(run_id, "backtest")}
    for event in ledger.events(run_id, "assessment"):
        if event.payload["decision"]["action"] == "approve":
            key = event.payload["key"]
            candidates[key] = {
                "key": key,
                "backtest_ref": backtests[key],
                "assessment_ref": event.seq,
                "holdout": verdicts.get(key, "not tested"),
            }
    counts = {
        "attempts": sum(1 for _ in ledger.events(run_id, "attempt")),
        "compile_failures": sum(1 for _ in ledger.events(run_id, "compile_failed")),
        "judged": len({a["key"] for a in assessments}),
        "approved": len(candidates),
        "holdout_passed": sum(v == "pass" for v in verdicts.values()),
        "holdout_failed": sum(v == "fail" for v in verdicts.values()),
    }
    payload = {"counts": counts, "failures": dict(+failures), "candidates": [*candidates.values()]}
    return ledger.append(run_id, "report_facts", payload).seq


def _shown(ledger: Ledger, seq: int, path: str, note: str = "") -> str:
    return f"{ref(seq, path)} = {resolve(ledger, f'{seq}:{path}')}{note}"


def _candidate_lines(ledger: Ledger, candidate: dict[str, Any]) -> list[str]:
    key, b, a = candidate["key"], candidate["backtest_ref"], candidate["assessment_ref"]
    lines = [f"key {key}: rule {rule(key)}, holdout {candidate['holdout']}"]
    for path in METRICS:
        with suppress(RefError):
            lines.append(f"  {_shown(ledger, b, path)}")
    sharpe, bench = f"{b}:result.metrics.sharpe", f"{b}:result.benchmark.sharpe"
    above = resolve(ledger, sharpe) > resolve(ledger, bench)
    word = "above" if above else "below"
    lines.append(
        f"  {cmp(sharpe, 'gt' if above else 'lt', bench)} = {word} (Sharpe vs buy-and-hold)"
    )
    lines.append(f"  {_shown(ledger, a, 'gate.deflated_sharpe.probability', ' (luck test)')}")
    return lines


def _cited(text: str) -> int:
    return sum(kind == "ref" for kind, _ in placeholders(text))


def _label(name: str) -> str:
    if name.startswith("objection_"):
        return f"times objection raised: {name.removeprefix('objection_').replace('_', ' ')}"
    return f"strategies failing gate check: {name.replace('_', ' ')}"


def check(draft: MemoDraft, ledger: Ledger, facts_seq: int) -> list[str]:
    payload = ledger.event(facts_seq).payload
    keys = {c["key"] for c in payload["candidates"]}
    refs = ("backtest_ref", "assessment_ref")
    allowed = {facts_seq} | {c[r] for c in payload["candidates"] for r in refs}
    texts = {"summary": draft.summary, "rejected": draft.rejected}
    texts |= {f"candidates.{i}.narrative": c.narrative for i, c in enumerate(draft.candidates)}
    texts |= {f"risks.{i}": r for i, r in enumerate(draft.risks)}
    errors = []
    for where, text in texts.items():
        errors += [f"{where}: {e}" for e in any_digits(text)]
        errors += [f"{where}: {e}" for e in check_placeholders(text, ledger, allowed, keys)]
    if _cited(draft.summary) < 1:
        errors.append("summary: cite at least one run figure with {{ref:...}}")
    for i, c in enumerate(draft.candidates):
        if _cited(c.narrative) < 2:
            errors.append(f"candidates.{i}.narrative: cite its key figures with {{{{ref:...}}}}")
    written = [c.key for c in draft.candidates]
    if sorted(written) != sorted(keys):
        errors.append(f"candidates: write exactly one entry for each of {sorted(keys) or 'none'}")
    return errors


def fallback(ledger: Ledger, facts_seq: int) -> MemoDraft:
    payload = ledger.event(facts_seq).payload
    f = facts_seq
    summary = (
        f"This run tried {ref(f, 'counts.attempts')} strategies. "
        f"{ref(f, 'counts.approved')} were approved in debate and "
        f"{ref(f, 'counts.holdout_passed')} passed the holdout check."
    )
    notes = []
    for c in payload["candidates"]:
        b = c["backtest_ref"]
        sharpe, bench = f"{b}:result.metrics.sharpe", f"{b}:result.benchmark.sharpe"
        result = ledger.event(b).payload["result"]
        op = "gt" if result["metrics"]["sharpe"] > result["benchmark"]["sharpe"] else "lt"
        notes.append(
            CandidateNote(
                key=c["key"],
                narrative=(
                    f"{rule(c['key'])} Development Sharpe {ref(b, 'result.metrics.sharpe')}, "
                    f"{cmp(sharpe, op, bench)} buy-and-hold at "
                    f"{ref(b, 'result.benchmark.sharpe')}; worst drawdown "
                    f"{ref(b, 'result.metrics.max_drawdown')} over {ref(b, 'result.trades.count')} "
                    f"trades. Holdout: {c['holdout']}."
                ),
            )
        )
    top = sorted(payload["failures"].items(), key=lambda kv: -kv[1])[:3]
    reasons = ", ".join(
        f"{name.replace('_', ' ')} ({ref(f, f'failures.{name}')})" for name, _ in top
    )
    return MemoDraft(
        summary=summary,
        candidates=notes,
        rejected=f"The most common reasons for rejection were: {reasons or 'none recorded'}.",
        risks=[
            "All figures come from the development window; the holdout reports only pass or fail.",
            "Trading costs are a flat estimate and real execution may be worse.",
            "Many strategies were tried, so some survivors may still owe their results to luck.",
        ],
    )


def report(ctx: AgentContext, facts_seq: int) -> Outcome[MemoDraft]:
    payload = ctx.ledger.event(facts_seq).payload
    seq, ledger = facts_seq, ctx.ledger
    facts_lines = [_shown(ledger, seq, f"counts.{k}", f" ({k})") for k in payload["counts"]]
    facts_lines += [
        _shown(ledger, seq, f"failures.{k}", f" ({_label(k)})") for k in payload["failures"]
    ]
    candidates = [line for c in payload["candidates"] for line in _candidate_lines(ledger, c)]
    fields = {"facts": "\n".join(facts_lines), "candidates": "\n".join(candidates) or "none"}
    return run_structured(
        ctx,
        "reporter",
        PROMPT,
        fields,
        MemoDraft,
        lambda d: check(d, ctx.ledger, facts_seq),
        lambda: fallback(ctx.ledger, facts_seq),
    )
