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
    step: str | None = None,
    automatic: bool = True,
) -> dict[str, Any]:
    """Returns the recorded assessment; `decision` is None if the gate was never reached.

    With a `step`, every event is keyed by it, so repeating the step after a crash is a no-op.
    """

    def keyed(name: str) -> str | None:
        return None if step is None else f"{step}/{name}"

    if step is not None and (done := ledger.find(f"{step}/assessment")) is not None:
        return done.payload
    snapshot, seed = client.snapshot_id, client.seed
    try:
        compiled = compile_strategy(raw, labels)
    except CompileFailed as exc:
        payload = {"snapshot": snapshot, "errors": exc.errors}
        ledger.append(run_id, "compile_failed", payload, key=keyed("compile_failed"))
        return {"stage": "compile", "errors": exc.errors, "decision": None}

    key = trial_key(compiled, seed)
    causality = client.call("check_causality", strategy=raw)
    attempt = _attempt(snapshot, key, compiled, causality)
    ledger.append(run_id, "attempt", attempt, key=keyed("attempt"))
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
        key=keyed("backtest"),
    )
    verdict = gate(result, key, trials_from_ledger(ledger, snapshot), seed)
    found = automatic_objections(result, compiled, skeletons) if automatic else []
    objections = [o.model_copy(update={"evidence_ref": event.seq}) for o in found]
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
    ledger.append(run_id, "assessment", assessment, key=keyed("assessment"))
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
    ledger: Ledger,
    run_id: str,
    client: EvaluatorClient,
    raw: dict[str, Any],
    labels: Sequence[str],
    key: str | None = None,
) -> dict[str, Any]:
    """Only strategies the Arbiter approved in this run may spend a holdout query."""
    if key is not None and (done := ledger.find(key)) is not None:
        return done.payload
    trial = trial_key(compile_strategy(raw, labels), client.seed)
    if not approved(ledger, run_id, client.snapshot_id, trial):
        raise PermissionError("only a strategy approved in this run may use the holdout")
    if not client.call("check_causality", strategy=raw)["passed"]:
        raise PermissionError("strategy failed the causality check")
    answer = client.call("holdout_check", strategy=raw)
    ledger.append(run_id, "holdout_verdict", {"key": trial, **answer}, key=key)
    return dict(answer)
