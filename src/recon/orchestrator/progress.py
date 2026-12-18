"""Read-only views of runs built from the ledger alone, shared by the CLI and the dashboard."""

import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from itertools import count
from pathlib import Path
from typing import Any, Literal

import numpy as np

from recon.agents.refs import placeholders, ref, render
from recon.config import MAX_LESSONS, RunSpec, derive_seed
from recon.judge.gatekeeper import (
    YEAR,
    GatePolicy,
    active_returns,
    expected_max_sharpe,
    failed_checks,
    null_maxima,
    sharpe_error,
    trials_from_ledger,
)
from recon.ledger import Event, Ledger, canonical_json

ENDED = frozenset({"approved", "rejected", "complete", "inconsistent", "halted"})


def running_pid(home: Path, run_id: str) -> int | None:
    path = home / "runs" / run_id / "pid"
    if not path.exists():
        return None
    pid = int(path.read_text())
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        return pid
    return pid


def run_status(ledger: Ledger, home: Path, run_id: str) -> str:
    if (end := ledger.find(f"{run_id}/end")) is not None:
        return str(end.payload["status"])
    if ledger.find(f"{run_id}/start") is None:
        return "unknown"
    if running_pid(home, run_id) not in (None, os.getpid()):
        return "running"
    asked = ledger.find(f"{run_id}/approval-requested")
    if asked is not None and ledger.find(f"{run_id}/approval") is None:
        return "awaiting approval"
    pauses = [e.seq for e in ledger.events(run_id, "run_paused")]
    resumes = [e.seq for e in ledger.events(run_id, "run_resumed")]
    return "paused" if pauses and pauses[-1] > max(resumes, default=0) else "interrupted"


@dataclass(frozen=True)
class Summary:
    run: str
    status: str
    spec: RunSpec
    cycles: list[dict[str, Any]]
    calls: Counter[str]
    stop: str | None
    verification: dict[str, Any] | None

    @property
    def strategies(self) -> int:
        return sum(c["attempts"] for c in self.cycles)

    @property
    def holdout_passes(self) -> int:
        return sum(c["holdout"] == "pass" for c in self.cycles)


def summary(ledger: Ledger, home: Path, run_id: str) -> Summary | None:
    start = ledger.find(f"{run_id}/start")
    if start is None:
        return None
    stopped = ledger.find(f"{run_id}/stopped")
    verified = ledger.find(f"{run_id}/verify")
    return Summary(
        run=run_id,
        status=run_status(ledger, home, run_id),
        spec=RunSpec.model_validate(start.payload["spec"]),
        cycles=[e.payload for e in ledger.events(run_id, "cycle_end")],
        calls=Counter(e.payload["source"] for e in ledger.events(run_id, "model_call")),
        stop=None if stopped is None else stopped.payload["reason"],
        verification=None if verified is None else verified.payload,
    )


@dataclass(frozen=True)
class Round:
    number: int
    quant: dict[str, Any]
    attempt: Event | None
    backtest: Event | None
    assessment: Event | None
    risk: dict[str, Any] | None


@dataclass(frozen=True)
class Cycle:
    number: int
    rounds: list[Round]
    end: dict[str, Any] | None


def _payload(ledger: Ledger, key: str) -> dict[str, Any] | None:
    event = ledger.find(key)
    return None if event is None else event.payload


def debate(ledger: Ledger, run_id: str) -> list[Cycle]:
    """Every cycle and round so far, including a cycle still in progress."""
    cycles: list[Cycle] = []
    for n in count(1):
        rounds = []
        for r in count(1):
            step = f"{run_id}/c{n}/r{r}"
            quant = _payload(ledger, f"{step}/quant")
            if quant is None:
                break
            rounds.append(
                Round(
                    r,
                    quant,
                    ledger.find(f"{step}/attempt"),
                    ledger.find(f"{step}/backtest"),
                    ledger.find(f"{step}/assessment"),
                    _payload(ledger, f"{step}/risk_manager"),
                )
            )
        end = _payload(ledger, f"{run_id}/c{n}/end")
        if not rounds and end is None:
            return cycles
        cycles.append(Cycle(n, rounds, end))
    raise AssertionError("unreachable")


def brief(ledger: Ledger, run_id: str) -> tuple[bool, list[str]] | None:
    """The Harvester's observations with figures filled in, and whether its fallback wrote them."""
    output = _payload(ledger, f"{run_id}/harvest/harvester")
    if output is None:
        return None
    texts = [render(o["text"], ledger) for o in output["output"]["observations"]]
    return output["fallback"], texts


def strategies(ledger: Ledger, run_id: str) -> list[dict[str, Any]]:
    rows = []
    for c in debate(ledger, run_id):
        for r in c.rounds:
            if r.assessment is None or r.attempt is None or r.backtest is None:
                continue
            a, result = r.assessment.payload, r.backtest.payload["result"]
            promoted = c.end is not None and c.end["key"] == a["key"]
            rows.append(
                {
                    "cycle": c.number,
                    "round": r.number,
                    "key": a["key"],
                    "family": r.attempt.payload["strategy"]["family"],
                    "decision": a["decision"]["action"],
                    "reason": a["decision"]["reason"],
                    "gate": "pass" if a["gate"]["passed"] else "fail",
                    "failed_checks": failed_checks(a["gate"]),
                    "objections": [o["code"] for o in a["objections"]],
                    "sharpe": result["metrics"]["sharpe"],
                    "buy_and_hold": result["benchmark"]["sharpe"],
                    "max_drawdown": result["metrics"]["max_drawdown"],
                    "trades": result["trades"]["count"],
                    "holdout": c.end["holdout"] if promoted and c.end else None,
                    "rule": r.attempt.payload["description"],
                    "backtest_seq": r.backtest.seq,
                    "assessment_seq": r.assessment.seq,
                }
            )
    return rows


def equity(result: dict[str, Any]) -> dict[str, list[float]]:
    """Growth of one unit over the development window, strategy against buy-and-hold."""
    return {
        name: np.cumprod(1 + np.asarray(result[field], dtype=float)).tolist()
        for name, field in (("strategy", "daily_returns"), ("buy_and_hold", "benchmark_returns"))
    }


def drawdown(wealth: list[float]) -> list[float]:
    curve = np.asarray(wealth, dtype=float)
    return (curve / np.maximum.accumulate(curve) - 1).tolist()


def luck_curve(days: int, n_trials: int) -> list[tuple[int, float]]:
    """Annualized Sharpe the luckiest of n unskilled trials would reach, per the Gatekeeper."""
    top = max(2 * n_trials, 20)
    return [(n, expected_max_sharpe(n, 1 / days) * math.sqrt(YEAR)) for n in range(1, top + 1)]


def search(ledger: Ledger, run_id: str) -> list[dict[str, Any]]:
    """Each verdict against the luck bar it faced, in the order the strategies were judged."""
    rows = []
    for e in ledger.events(run_id, "assessment"):
        a, dsr = e.payload, e.payload["gate"]["deflated_sharpe"]
        result = ledger.event(a["backtest_ref"]).payload["result"]
        rows.append(
            {
                "step": _step(e),
                "key": a["key"],
                "trials": dsr["n_trials"],
                "sharpe": dsr["sharpe"],
                "luck": dsr["luck_sharpe"],
                "probability": dsr["probability"],
                "error": sharpe_error(active_returns(result)),
                "days": result["days"],
                "decision": a["decision"]["action"],
            }
        )
    return rows


def reality_null(ledger: Ledger, assessment_seq: int) -> np.ndarray:
    """The bootstrap behind a recorded reality check, rebuilt from the trials it counted."""
    event = ledger.event(assessment_seq)
    start = ledger.find(f"{event.run_id}/start")
    assert start is not None
    trials = trials_from_ledger(ledger, event.payload["snapshot"], before=assessment_seq)
    pool = np.vstack(list(trials.values()))
    seed = derive_seed(start.payload["spec"]["seed"], "gate")
    return null_maxima(pool[pool.std(axis=1, ddof=1) > 0], GatePolicy(), seed)


@dataclass(frozen=True)
class Link:
    """Event `source` used event `target`. `counts` marks trials a luck test had to allow for."""

    source: int
    target: int
    kind: Literal["cites", "reads", "derives", "counts"]


def _cited(text: str) -> set[int]:
    found = {part for _, body in placeholders(text) for part in body.split("|")}
    heads = (part.partition(":")[0].strip() for part in found if ":" in part)
    return {int(head) for head in heads if head.isdecimal()}


def links(ledger: Ledger, run_id: str) -> list[Link]:
    """Which earlier events each event was built from, as recorded or keyed in the ledger."""
    found: dict[tuple[int, int], Link] = {}
    last: dict[str, int] = {}
    backtests: list[int] = []
    lessons: list[int] = []

    def add(source: Event, kind: Literal["cites", "reads", "derives", "counts"], *to: int) -> None:
        for target in to:
            found.setdefault((source.seq, target), Link(source.seq, target, kind))

    def seen(*names: str) -> list[int]:
        return [last[n] for n in names if n in last]

    def latest(*names: str) -> list[int]:
        return sorted(seen(*names))[-1:]

    for e in ledger.events(run_id):
        p, name = e.payload, e.kind
        if e.kind == "agent_output":
            name, output = p["role"], p["output"]
            if name == "harvester":
                add(e, "cites", *{c for o in output["observations"] for c in o["cites"]})
            elif name == "quant":
                add(e, "reads", *seen("harvester"), *lessons[-MAX_LESSONS:])
                if not _step(e).endswith("/r1"):
                    add(e, "reads", *seen("backtest", "assessment"))
            elif name == "risk_manager":
                add(e, "cites", *{o["evidence_ref"] for o in output["objections"]})
                add(e, "reads", *seen("backtest"))
            elif name == "reporter":
                add(e, "cites", *_cited(canonical_json(output)))
                add(e, "reads", *seen("report_facts"))
        elif e.kind == "attempt":
            add(e, "derives", *seen("quant"))
        elif e.kind == "backtest":
            add(e, "derives", *seen("attempt"))
        elif e.kind == "assessment":
            reviewed = [r for r in seen("risk_manager") if r > p["backtest_ref"]]
            add(e, "derives", p["backtest_ref"], *reviewed)
            add(e, "counts", *backtests)
        elif e.kind in ("holdout_verdict", "cycle_end"):
            add(e, "derives", *latest("quant", "assessment", "holdout_verdict"))
        elif e.kind == "run_stopped":
            add(e, "derives", *lessons)
        elif e.kind == "verification":
            add(e, "derives", *seen("reporter", "reliability"))
        elif e.kind == "report_facts":
            add(e, "derives", *seen("run_stopped"))
        elif e.kind in ("approval_requested", "approval", "run_end"):
            add(e, "derives", *latest("verification", "approval_requested", "approval"))
        if e.kind == "backtest":
            backtests.append(e.seq)
        if e.kind == "cycle_end":
            lessons.append(e.seq)
        last[name] = e.seq
    return list(found.values())


def claims(ledger: Ledger, run_id: str) -> list[tuple[int, str, str, str]]:
    """Every figure a model cited: the event it wrote, its role, the reference and the value."""
    return [
        (e.seq, e.payload["role"], body, render(ref(*_split(body)), ledger))
        for e in ledger.events(run_id, "agent_output")
        for kind, body in placeholders(canonical_json(e.payload["output"]))
        if kind == "ref"
    ]


def _split(body: str) -> tuple[int, str]:
    seq, _, path = body.partition(":")
    return int(seq), path


STAGES = (
    ("harvest", "harvest/harvester"),
    ("cycle", "stopped"),
    ("report", "report/reporter"),
    ("verify", "verify"),
    ("approval", "approval"),
    ("finish", "end"),
)


def stages(ledger: Ledger, run_id: str) -> list[tuple[str, str]]:
    """The run graph's nodes in order, each `done`, `active` or `waiting`."""
    done = [ledger.find(f"{run_id}/{key}") is not None for _, key in STAGES]
    current = len(done) if done[-1] else done.index(False)
    return [
        (name, "done" if ok else "active" if i == current else "waiting")
        for i, ((name, _), ok) in enumerate(zip(STAGES, done, strict=True))
    ]


def experiment_runs(home: Path) -> list[tuple[Path, str]]:
    """Homes of the research runs under `experiments/`, replays left out, with their run ids."""
    homes = sorted(p.parent for p in home.glob("experiments/*/*/*/ledger.db") if "~" not in str(p))
    # random-search baselines never call a model, so they have no cassettes
    return [(h, f"{h.parent.name}-{h.name}") for h in homes if (h / "cassettes").exists()]


@dataclass(frozen=True)
class Telemetry:
    tokens_in: int
    tokens_out: int
    mean_latency_s: float | None
    repairs: int
    fallbacks: int
    elapsed_s: float
    last_event: str


def telemetry(ledger: Ledger, run_id: str) -> Telemetry:
    events = list(ledger.events(run_id))
    calls = [e.payload for e in events if e.kind == "model_call"]
    outputs = [e.payload for e in events if e.kind == "agent_output"]
    stamps = [datetime.fromisoformat(e.recorded_at) for e in events]
    return Telemetry(
        tokens_in=sum(c["input_tokens"] for c in calls),
        tokens_out=sum(c["output_tokens"] for c in calls),
        mean_latency_s=float(np.mean([c["latency_s"] for c in calls])) if calls else None,
        repairs=sum(not o["fallback"] and not o["first_try_valid"] for o in outputs),
        fallbacks=sum(o["fallback"] for o in outputs),
        elapsed_s=(stamps[-1] - stamps[0]).total_seconds() if stamps else 0.0,
        last_event=f"#{events[-1].seq} {events[-1].kind}" if events else "-",
    )


def _step(e: Event) -> str:
    return (e.key or "").partition("/")[2].rpartition("/")[0]


def describe(e: Event) -> str | None:
    """One line on what an event recorded, or None for bookkeeping events."""
    p, step = e.payload, _step(e)
    match e.kind:
        case "run_started":
            spec = p["spec"]
            return f"START       {spec['snapshot']} autonomy={spec['autonomy']} seed={spec['seed']}"
        case "tool_call":
            return f"TOOL        {p['tool']}"
        case "model_call":
            verdict = "valid" if p["valid"] else f"invalid ({len(p['errors'])} errors)"
            return (
                f"MODEL       {p['role']:<12} try {p['attempt']} {p['profile']:<10} "
                f"{p['source']:<8} {p['latency_s']:>6.2f}s {verdict}"
            )
        case "agent_output":
            how = f"FALLBACK: {p['reason']}" if p["fallback"] else f"ok after {p['attempts']} try"
            line = f"AGENT       {p['role']:<12} {step:<16} {how}"
            output = p["output"]
            if p["role"] == "quant":
                line += f" | {output['action']} {output.get('family') or ''}".rstrip()
            return line
        case "attempt":
            return f"COMPILE     {step:<16} key={p['key']} causal={p['causal']}"
        case "backtest":
            m, b = p["result"]["metrics"], p["result"]["benchmark"]
            return f"BACKTEST    {step:<16} sharpe={m['sharpe']} vs b&h={b['sharpe']}"
        case "assessment":
            gate = "PASS" if p["gate"]["passed"] else "FAIL " + ",".join(failed_checks(p["gate"]))
            codes = ",".join(f"{o['code']}:{o['severity']}" for o in p["objections"]) or "-"
            decision = p["decision"]
            return (
                f"JUDGE       {step:<16} gate={gate} objections={codes} "
                f"-> {decision['action'].upper()} ({decision['reason']})"
            )
        case "holdout_verdict":
            return f"HOLDOUT     key={p['key']} {p['verdict'].upper()} left={p['queries_left_run']}"
        case "holdout_refused":
            return f"HOLDOUT     refused: {p['reason']}"
        case "cycle_end":
            return f"CYCLE       c{p['cycle']} {p['family'] or '-'} -> {p['outcome'].upper()}"
        case "run_stopped":
            return f"SUPERVISOR  stop: {p['reason']}"
        case "verification":
            state = "OK" if p["ok"] else f"FAILED {len(p['problems'])} problems"
            return f"VERIFY      {state} figures={p['placeholders']} comparisons={p['comparisons']}"
        case "approval_requested":
            return "GATE        awaiting human approval"
        case "approval":
            return f"GATE        {p['decision'].upper()} note={p.get('note') or '-'}"
        case "run_end":
            return f"END         {p['status'].upper()}"
        case "final_exam":
            return "EXAM        final exam taken; see the addendum"
        case "run_paused" | "run_resumed" | "evaluator_restarted" | "run_error":
            detail = f" {p['type']}: {p['message']}" if e.kind == "run_error" else ""
            return f"{e.kind.upper().replace('_', ' '):<12}{detail}"
    return None


def trace(ledger: Ledger, run_id: str) -> list[str]:
    """The run as a chronological, one-line-per-decision log."""
    lines = []
    for e in ledger.events(run_id):
        if (line := describe(e)) is not None:
            lines.append(f"{e.seq:>6}  {e.recorded_at[11:19]}  {line}")
    return lines


def reliability(ledger: Ledger, run_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Per-role model behaviour, and every fallback that fired with its reason."""
    calls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    outputs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in ledger.events(run_id, "model_call"):
        calls[e.payload["role"]].append(e.payload)
    for e in ledger.events(run_id, "agent_output"):
        outputs[e.payload["role"]].append(e.payload)
    roles = []
    for role in sorted(calls.keys() | outputs.keys()):
        c, o = calls[role], outputs[role]
        roles.append(
            {
                "role": role,
                "outputs": len(o),
                "first_try_valid": sum(x["first_try_valid"] for x in o),
                "repaired": sum(not x["fallback"] and not x["first_try_valid"] for x in o),
                "fallbacks": sum(x["fallback"] for x in o),
                "calls": len(c),
                "live_calls": sum(x["source"] == "live" for x in c),
                "failovers": sum(x["failover"] for x in c),
                "mean_latency_s": round(float(np.mean([x["latency_s"] for x in c])), 2)
                if c
                else None,
                "tokens_in": sum(x["input_tokens"] for x in c),
                "tokens_out": sum(x["output_tokens"] for x in c),
                "models": ", ".join(sorted({f"{x['profile']} ({x['model']})" for x in c})),
            }
        )
    fallbacks = [
        {"role": e.payload["role"], "reason": e.payload["reason"], "event": e.seq}
        for e in ledger.events(run_id, "agent_output")
        if e.payload["fallback"]
    ]
    return roles, fallbacks


def runs(ledger: Ledger, home: Path) -> list[dict[str, Any]]:
    """Every run in the ledger, research runs and agent-free baselines alike, oldest first."""
    rows: dict[str, dict[str, Any]] = {}
    for e in ledger.events():
        row = rows.setdefault(
            e.run_id,
            {"run": e.run_id, "kind": "other", "status": None, "attempts": 0}
            | {"approved": 0, "holdout_passes": 0, "model_calls": 0},
        )
        if e.kind == "run_started":
            row["kind"] = f"research ({e.payload['spec']['autonomy']})"
        row["attempts"] += e.kind == "attempt"
        row["approved"] += e.kind == "assessment" and e.payload["decision"]["action"] == "approve"
        row["holdout_passes"] += e.kind == "holdout_verdict" and e.payload["verdict"] == "pass"
        row["model_calls"] += e.kind == "model_call"
    for row in rows.values():
        if row["kind"] != "other":
            row["status"] = run_status(ledger, home, row["run"])
    return list(rows.values())
