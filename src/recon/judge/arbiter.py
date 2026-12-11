"""Plain-code rules that end, revise or approve a debate round, and decide which families rest."""

from collections.abc import Sequence
from typing import Literal

from recon.config import Family, Frozen
from recon.judge.risk import Objection


class Decision(Frozen):
    action: Literal["approve", "revise", "end"]
    reason: str


def arbitrate(
    *,
    gate_passed: bool,
    objections: Sequence[Objection],
    veto: bool,
    round_number: int,
    max_rounds: int,
    stalled: bool,
) -> Decision:
    severe = [o.code for o in objections if o.severity == "severe"]
    blocking = [o.code for o in objections if o.severity == "high"]
    if stalled:
        return Decision(action="end", reason="stalled: the proposal did not meaningfully change")
    if veto:
        return Decision(action="end", reason="vetoed by the Risk Manager")
    if severe:
        return Decision(action="end", reason=f"severe objection: {', '.join(severe)}")
    if gate_passed and not blocking:
        return Decision(
            action="approve", reason="clean pass: gate passed with no blocking objections"
        )
    if round_number >= max_rounds:
        return Decision(action="end", reason="debate rounds exhausted")
    why = ["gate failed"] if not gate_passed else []
    return Decision(action="revise", reason="; ".join(why + [f"blocking: {c}" for c in blocking]))


def is_stalled(fingerprint: str, skeleton: str, earlier_rounds: Sequence[tuple[str, str]]) -> bool:
    """Stalled if the strategy repeats this cycle or barely differs from the previous round."""
    if any(fp == fingerprint for fp, _ in earlier_rounds):
        return True
    return bool(earlier_rounds) and earlier_rounds[-1][1] == skeleton


def resting_families(
    cycles: Sequence[tuple[Family, bool]], rest_after: int = 2, rest_for: int = 3
) -> set[Family]:
    """Families resting for the next cycle; `cycles` lists (family, promoted) oldest first."""
    streak: dict[Family, int] = {}
    rest_until: dict[Family, int] = {}
    for index, (family, promoted) in enumerate(cycles):
        streak[family] = 0 if promoted else streak.get(family, 0) + 1
        if streak[family] >= rest_after:
            rest_until[family], streak[family] = index + rest_for, 0
    return {family for family, until in rest_until.items() if len(cycles) <= until}
