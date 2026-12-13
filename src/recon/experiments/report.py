"""The results document: every run of every experiment, with Wilson intervals on each rate."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from recon.experiments.runner import run_id
from recon.experiments.spec import ExperimentSpec, World
from recon.ledger import Ledger
from recon.orchestrator import progress

# fragments of the error messages a reply gets when one of its figures is unbound or false
FIGURE_ERRORS = (
    "placeholder",
    "comparison",
    "no digits",
    "not among the events",
    "malformed reference",
    "has no value",
    "is not a number",
)
TESTED = (
    ("Causality bug suite", "tests/test_causality.py", "every injected look-ahead bug is caught"),
    (
        "Fault and crash tolerance",
        "tests/test_run.py tests/test_agents.py tests/test_llm.py",
        "garbled replies, rate limits, evaluator crash, crash at any step then resume",
    ),
)


@dataclass(frozen=True)
class Result:
    arm: str
    kind: str
    world: World
    run: str
    status: str
    tried: int = 0
    approved: int = 0
    holdout_passes: int = 0
    naive_accepts: int = 0
    calls: int = 0
    live_calls: int = 0
    outputs: int = 0
    first_try: int = 0
    fallbacks: int = 0
    figure_rejections: int = 0
    verified: bool | None = None
    minutes: float = 0.0
    error: str | None = None
    replay: dict[str, Any] | None = None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes in n trials."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def rate(k: int, n: int) -> str:
    low, high = wilson(k, n)
    return f"{k}/{n} = {k / n:.0%} [{low:.0%}, {high:.0%}]" if n else "no runs"


def _naive(backtests: Sequence[dict[str, Any]]) -> int:
    """Strategies the naive rule would accept: positive Sharpe that beats buy-and-hold."""
    accepted = set()
    for b in backtests:
        sharpe, bench = b["result"]["metrics"]["sharpe"], b["result"]["benchmark"]["sharpe"]
        if sharpe is not None and sharpe > 0 and sharpe > (bench or 0.0):
            accepted.add(b["key"])
    return len(accepted)


def collect(root: Path, spec: ExperimentSpec) -> list[Result]:
    results = []
    for name, arm, world in spec.runs():
        home, run = spec.home(root, name, world), run_id(name, world)
        if not (home / "ledger.db").exists():
            results.append(Result(name, arm.kind, world, run, "not run"))
            continue
        with Ledger(home / "ledger.db", readonly=True) as ledger:
            events = list(ledger.events(run))
            payloads = [(e.kind, e.payload) for e in events]
            calls = [p for k, p in payloads if k == "model_call"]
            outputs = [p for k, p in payloads if k == "agent_output"]
            errors = [p for k, p in payloads if k == "run_error"]
            verified = ledger.find(f"{run}/verify")
            replay = ledger.find(f"{run}~replay/result")
            if arm.kind == "research":
                status = progress.run_status(ledger, home, run)
            else:
                status = "complete" if ledger.find(f"{run}/end") else "interrupted"
            stamps = [datetime.fromisoformat(e.recorded_at) for e in events]
            results.append(
                Result(
                    arm=name,
                    kind=arm.kind,
                    world=world,
                    run=run,
                    status=status,
                    tried=len({p["key"] for k, p in payloads if k == "attempt"}),
                    approved=sum(
                        k == "assessment" and p["decision"]["action"] == "approve"
                        for k, p in payloads
                    ),
                    holdout_passes=sum(
                        k == "holdout_verdict" and p["verdict"] == "pass" for k, p in payloads
                    ),
                    naive_accepts=_naive([p for k, p in payloads if k == "backtest"]),
                    calls=len(calls),
                    live_calls=sum(c["source"] == "live" for c in calls),
                    outputs=len(outputs),
                    first_try=sum(o["first_try_valid"] for o in outputs),
                    fallbacks=sum(o["fallback"] for o in outputs),
                    figure_rejections=sum(
                        any(f in e for e in c["errors"] for f in FIGURE_ERRORS) for c in calls
                    ),
                    verified=None if verified is None else verified.payload["ok"],
                    minutes=(stamps[-1] - stamps[0]).total_seconds() / 60 if stamps else 0.0,
                    error=errors[-1]["message"] if errors else None,
                    replay=None if replay is None else replay.payload,
                )
            )
    return results


def _section(spec: ExperimentSpec, results: Sequence[Result]) -> list[str]:
    lines = [f"## {spec.name}", "", spec.description.strip(), ""]
    lines += [
        "| arm | world | finished runs | holdout pass in run | naive rule accepts in run "
        "| mean tried |",
        "|---|---|---|---|---|---|",
    ]
    for arm in spec.arms:
        for kind in dict.fromkeys(w.kind for w in spec.worlds):
            group = [
                r
                for r in results
                if r.arm == arm and r.world.kind == kind and r.status in progress.ENDED
            ]
            n = len(group)
            meaning = "false discovery" if kind == "null" else "detection"
            passed = sum(r.holdout_passes > 0 for r in group)
            naive = sum(r.naive_accepts > 0 for r in group)
            tried = sum(r.tried for r in group) / n if n else 0.0
            lines.append(
                f"| {arm} | {kind} | {n} | {meaning}: {rate(passed, n)} | {rate(naive, n)} "
                f"| {tried:.1f} |"
            )
    research = [r for r in results if r.kind == "research" and r.status in progress.ENDED]
    if research:
        lines += [
            "",
            "| arm | agent outputs valid first time | fallbacks | replies rejected for "
            "unbound or false figures | memos verified |",
            "|---|---|---|---|---|",
        ]
        for arm in dict.fromkeys(r.arm for r in research):
            group = [r for r in research if r.arm == arm]
            outputs = sum(r.outputs for r in group)
            first = sum(r.first_try for r in group)
            calls = sum(r.calls for r in group)
            caught = sum(r.figure_rejections for r in group)
            memos = [r for r in group if r.verified is not None]
            lines.append(
                f"| {arm} | {rate(first, outputs)} | {sum(r.fallbacks for r in group)} "
                f"| {caught} of {calls} replies | {sum(bool(r.verified) for r in memos)}"
                f"/{len(memos)} |"
            )
    replays = [r for r in results if r.replay is not None]
    if replays:
        lines += [
            "",
            "| run | two replays byte-identical | replay matches original |",
            "|---|---|---|",
        ]
        for r in replays:
            assert r.replay is not None
            lines.append(
                f"| {r.run} | {r.replay['identical_ledgers']} | {r.replay['matches_original']} |"
            )
    lines += [
        "",
        "Every run:",
        "",
        "| run | status | tried | approved | holdout pass | naive accepts | model calls (live) "
        "| minutes | last error |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        error = (r.error or "").replace("|", "/")[:80]
        lines.append(
            f"| {r.run} | {r.status} | {r.tried} | {r.approved} | {r.holdout_passes} "
            f"| {r.naive_accepts} | {r.calls} ({r.live_calls}) | {r.minutes:.1f} | {error} |"
        )
    return lines + [""]


def report(root: Path, specs: Sequence[ExperimentSpec]) -> str:
    lines = [
        "# Recon results",
        "",
        "Generated by `recon experiment report` from the ledgers of every run below, failed and "
        "unfinished runs included. Rates are shares of finished runs; brackets are 95% Wilson "
        "intervals, which stay wide at these sample sizes. On a null world any holdout pass is "
        "a false discovery; on a planted world it is a detection. The naive rule accepts any "
        "strategy "
        "whose development Sharpe is positive and beats buy-and-hold.",
        "",
    ]
    for spec in specs:
        lines += _section(spec, collect(root, spec))
    lines += ["## Experiments covered by automated tests", ""]
    lines += [f"- **{name}** (`pytest {files}`): {what}." for name, files, what in TESTED]
    return "\n".join(lines) + "\n"
