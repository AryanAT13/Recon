from typing import Any

import pytest
from test_gatekeeper import report

from recon.judge.arbiter import arbitrate, is_stalled, resting_families
from recon.judge.risk import Objection, automatic_objections
from recon.strategy.compiler import Compiled, compile_strategy

LABELS = [f"A{i:02d}" for i in range(1, 11)]
SMA = {
    "family": "trend",
    "exit": {"op": "lt", "left": {"ind": "close"}, "right": {"ind": "sma", "window": 50}},
}


def compiled(window: int = 50, **fields: Any) -> Compiled:
    entry = {"op": "gt", "left": {"ind": "close"}, "right": {"ind": "sma", "window": window}}
    return compile_strategy(SMA | {"entry": entry} | fields, LABELS)


def codes(result: dict[str, Any], strategy: Compiled | None = None, **earlier: str) -> set[str]:
    found = automatic_objections(result, strategy or compiled(), earlier)
    return {o.code for o in found}


def test_clean_result_draws_no_objections() -> None:
    assert codes(report()) == set()


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"metrics": {"sharpe": 3.5, "max_drawdown": -0.1}}, "suspiciously_perfect"),
        ({"trades": {"count": 100, "win_rate": 0.9}}, "suspiciously_perfect"),
        ({"metrics": {"sharpe": 1.0, "max_drawdown": -0.4}}, "deep_drawdown"),
        ({"cost_sensitivity": {"1x": 0.5, "2x": 0.1, "3x": -0.2}}, "cost_fragile"),
        ({"trades": {"count": 10, "win_rate": 0.6}}, "too_few_trades"),
        ({"concentration": {"top3_gain_share": 1.0, "assets_traded": 2}}, "too_few_assets"),
        ({"concentration": {"top3_gain_share": 0.8, "assets_traded": 20}}, "concentrated"),
    ],
)
def test_each_weakness_is_flagged(overrides: dict[str, Any], expected: str) -> None:
    assert codes(report(**overrides)) == {expected}


def test_complexity_and_near_duplicates_are_flagged() -> None:
    first, tweak = compiled(50), compiled(52)
    assert first.skeleton == tweak.skeleton
    assert codes(report(), tweak, **{first.skeleton: first.fingerprint}) == {"near_duplicate"}
    assert codes(report(), first, **{first.skeleton: first.fingerprint}) == set()

    clauses = [
        {"op": "gt", "left": {"ind": "momentum", "window": w}, "right": 0} for w in (5, 20, 60, 120)
    ]
    busy = compiled(entry={"op": "and", "args": clauses})
    assert "complex" in codes(report(), busy)


def objection(severity: str) -> Objection:
    return Objection.model_validate({"code": "x", "severity": severity, "message": "m"})


@pytest.mark.parametrize(
    ("gate_passed", "severities", "veto", "round_number", "stalled", "action"),
    [
        (True, [], False, 1, False, "approve"),
        (True, ["medium"], False, 1, False, "approve"),
        (True, ["high"], False, 1, False, "revise"),
        (False, [], False, 1, False, "revise"),
        (False, [], False, 3, False, "end"),
        (True, ["severe"], False, 1, False, "end"),
        (True, [], True, 1, False, "end"),
        (True, [], False, 1, True, "end"),
    ],
)
def test_arbiter_rules(
    gate_passed: bool,
    severities: list[str],
    veto: bool,
    round_number: int,
    stalled: bool,
    action: str,
) -> None:
    decision = arbitrate(
        gate_passed=gate_passed,
        objections=[objection(s) for s in severities],
        veto=veto,
        round_number=round_number,
        max_rounds=3,
        stalled=stalled,
    )
    assert decision.action == action


def test_stall_means_a_repeat_or_a_cosmetic_change() -> None:
    rounds = [("fp1", "sk1"), ("fp2", "sk2")]
    assert is_stalled("fp1", "sk9", rounds)
    assert is_stalled("fp3", "sk2", rounds)
    assert not is_stalled("fp3", "sk1", rounds)
    assert not is_stalled("fp1", "sk1", [])


def test_families_rest_after_two_empty_cycles_then_return() -> None:
    assert resting_families([("trend", False)]) == set()
    two_misses = [("trend", False), ("breakout", True), ("trend", False)]
    assert resting_families(two_misses) == {"trend"}
    later = [*two_misses, ("breakout", False), ("mean_reversion", False), ("breakout", True)]
    assert resting_families(later) == set()
    assert resting_families([("trend", False), ("trend", True), ("trend", False)]) == set()
