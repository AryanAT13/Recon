"""Read-only views of runs built from the ledger alone, shared by the CLI and the dashboard."""

import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Any

import numpy as np

from recon.agents.refs import render
from recon.config import RunSpec
from recon.judge.gatekeeper import failed_checks
from recon.ledger import Event, Ledger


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
                }
            )
    return rows


def equity(result: dict[str, Any]) -> dict[str, list[float]]:
    """Growth of one unit over the development window, strategy against buy-and-hold."""
    return {
        name: np.cumprod(1 + np.asarray(result[field], dtype=float)).tolist()
        for name, field in (("strategy", "daily_returns"), ("buy_and_hold", "benchmark_returns"))
    }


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
