"""Supervisor: plain-code rules for whether a run continues, and the lessons each cycle leaves."""

from collections.abc import Mapping, Sequence
from typing import Any

from recon.config import Budgets, Family
from recon.judge.arbiter import resting_families
from recon.judge.gatekeeper import failed_checks

Cycle = Mapping[str, Any]


def resting(cycles: Sequence[Cycle]) -> set[Family]:
    """A family rests after repeated cycles that promoted nothing through the holdout."""
    tried = [(c["family"], c["holdout"] == "pass") for c in cycles if c["family"]]
    return resting_families(tried)


def stop_reason(cycles: Sequence[Cycle], budgets: Budgets, allowed: Sequence[Family]) -> str | None:
    if sum(c["holdout"] == "pass" for c in cycles) >= budgets.promote_target:
        return "promotion target reached"
    if len(cycles) >= budgets.max_cycles:
        return "cycle budget spent"
    if sum(c["attempts"] for c in cycles) >= budgets.max_strategies:
        return "strategy budget spent"
    if not set(allowed) - resting(cycles):
        return "no ideas left: every allowed family is resting"
    if len(cycles) >= 2 and all(c["outcome"] == "declined" for c in cycles[-2:]):
        return "no ideas left: the Quant declined twice in a row"
    return None


def lesson(
    number: int,
    family: str | None,
    outcome: str,
    rounds: Sequence[Mapping[str, Any]],
    holdout: str | None,
) -> str:
    """One line built from outcome codes only; the Quant reads the most recent ones."""
    if not rounds:
        return f"cycle {number}: the Quant declined to propose"
    last = rounds[-1]
    parts = [f"cycle {number}, {family}: {outcome} after {len(rounds)} round(s)"]
    parts.append(f"arbiter: {last['decision']['reason']}")
    if failed := failed_checks(last["gate"]):
        parts.append(f"gate failed {', '.join(failed)}")
    objections = sorted({f"{o['code']} ({o['severity']})" for r in rounds for o in r["objections"]})
    if objections:
        parts.append(f"objections {', '.join(objections)}")
    if holdout is not None:
        parts.append(f"holdout {holdout}")
    return "; ".join(parts)
