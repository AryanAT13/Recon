"""One strategy through every deterministic check, each step recorded in the ledger."""

from collections.abc import Callable, Sequence
from typing import Any

from recon.evaluator.client import EvaluatorClient
from recon.judge.arbiter import Decision, arbitrate
from recon.judge.gatekeeper import BACKTEST_EVENT, gate, trials_from_ledger
from recon.judge.risk import Objection, automatic_objections
from recon.ledger import Ledger
from recon.strategy.compiler import Compiled, CompileFailed, compile_strategy, trial_key

# returns judgement objections and a veto, given the backtest event, gate and auto objections
Reviewer = Callable[[Compiled, int, dict[str, Any], list[Objection]], tuple[list[Objection], bool]]


def earlier_skeletons(ledger: Ledger, snapshot: str, exclude: str) -> dict[str, str]:
    return {
        e.payload["skeleton"]: e.payload["fingerprint"]
        for e in ledger.events(kind=BACKTEST_EVENT)
        if e.payload["snapshot"] == snapshot and e.payload["key"] != exclude
    }


def assess(
    ledger: Ledger,
    run_id: str,
    client: EvaluatorClient,
    raw: dict[str, Any],
    labels: Sequence[str],
    *,
    round_number: int = 1,
    max_rounds: int = 1,
    stalled: bool = False,
    reviewer: Reviewer | None = None,
) -> dict[str, Any]:
    """Returns the recorded assessment; `decision` is None if the gate was never reached."""
    snapshot, seed = client.snapshot_id, client.seed
    try:
        compiled = compile_strategy(raw, labels)
    except CompileFailed as exc:
        ledger.append(run_id, "compile_failed", {"snapshot": snapshot, "errors": exc.errors})
        return {"stage": "compile", "errors": exc.errors, "decision": None}

    key = trial_key(compiled, seed)
    causality = client.call("check_causality", strategy=raw)
    ledger.append(run_id, "attempt", _attempt(snapshot, key, compiled, causality))
    if not causality["passed"]:
        return {"stage": "causality", "key": key, "decision": None}

    result = client.call("backtest", strategy=raw)
    skeletons = earlier_skeletons(ledger, snapshot, key)
    event = ledger.append(
        run_id,
        BACKTEST_EVENT,
        {
            "snapshot": snapshot,
            "key": key,
            "fingerprint": compiled.fingerprint,
            "skeleton": compiled.skeleton,
            "result": result,
        },
    )
    verdict = gate(result, key, trials_from_ledger(ledger, snapshot), seed)
    objections = [
        o.model_copy(update={"evidence_ref": event.seq})
        for o in automatic_objections(result, compiled, skeletons)
    ]
    veto = False
    if reviewer is not None:
        extra, veto = reviewer(compiled, event.seq, verdict, objections)
        objections += extra
    decision: Decision = arbitrate(
        gate_passed=verdict["passed"],
        objections=objections,
        veto=veto,
        round_number=round_number,
        max_rounds=max_rounds,
        stalled=stalled,
    )
    assessment = {
        "stage": "judged",
        "snapshot": snapshot,
        "key": key,
        "fingerprint": compiled.fingerprint,
        "backtest_ref": event.seq,
        "gate": verdict,
        "objections": [o.model_dump() for o in objections],
        "veto": veto,
        "decision": decision.model_dump(),
    }
    ledger.append(run_id, "assessment", assessment)
    return assessment


def _attempt(
    snapshot: str, key: str, compiled: Compiled, causality: dict[str, Any]
) -> dict[str, Any]:
    return {
        "snapshot": snapshot,
        "key": key,
        "fingerprint": compiled.fingerprint,
        "skeleton": compiled.skeleton,
        "description": compiled.description,
        "strategy": compiled.strategy.model_dump(mode="json", exclude_none=True),
        "causal": causality["passed"],
        "violations": causality["violations"],
    }


def approved(ledger: Ledger, run_id: str, snapshot: str, key: str) -> bool:
    return any(
        e.payload["snapshot"] == snapshot
        and e.payload["key"] == key
        and e.payload["decision"]["action"] == "approve"
        for e in ledger.events(run_id, "assessment")
    )


def holdout_check(
    ledger: Ledger, run_id: str, client: EvaluatorClient, raw: dict[str, Any], labels: Sequence[str]
) -> dict[str, Any]:
    """Only strategies the Arbiter approved in this run may spend a holdout query."""
    key = trial_key(compile_strategy(raw, labels), client.seed)
    if not approved(ledger, run_id, client.snapshot_id, key):
        raise PermissionError("only a strategy approved in this run may use the holdout")
    if not client.call("check_causality", strategy=raw)["passed"]:
        raise PermissionError("strategy failed the causality check")
    answer = client.call("holdout_check", strategy=raw)
    ledger.append(run_id, "holdout_verdict", {"key": key, **answer})
    return dict(answer)
