from pathlib import Path
from typing import Any

import numpy as np
import pytest

from recon.judge.gatekeeper import (
    GatePolicy,
    active_returns,
    bootstrap_weights,
    deflated_sharpe,
    expected_max_sharpe,
    gate,
    reality_check,
    structural_checks,
    trials_from_ledger,
)
from recon.ledger import Ledger

DAYS = 1000


def report(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "metrics": {"sharpe": 1.2, "max_drawdown": -0.15},
        "benchmark": {"sharpe": 0.8},
        "trades": {"count": 200, "win_rate": 0.55},
        "share_positive_years": 0.75,
        "cost_sensitivity": {"1x": 1.2, "2x": 1.0, "3x": 0.8},
        "concentration": {"top3_gain_share": 0.3, "assets_traded": 20},
    }
    return base | overrides


def noise(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.01, (n, DAYS))


def test_expected_luck_grows_with_trials() -> None:
    assert expected_max_sharpe(1, 1.0) == 0
    lucks = [expected_max_sharpe(n, 1.0) for n in (2, 10, 100, 1000)]
    assert lucks == sorted(lucks)
    assert 2.4 < lucks[2] < 2.6


def test_deflated_sharpe_separates_skill_from_luck() -> None:
    rng = np.random.default_rng(0)
    skilled = rng.normal(0.002, 0.01, DAYS)
    assert deflated_sharpe(skilled, 100)["probability"] > 0.99
    luckiest = max(noise(100, 1), key=lambda r: r.mean() / r.std())
    assert deflated_sharpe(luckiest, 1)["probability"] > 0.95
    assert deflated_sharpe(luckiest, 100)["probability"] < 0.5


def test_bootstrap_resamples_every_day_count() -> None:
    weights = bootstrap_weights(days=50, samples=20, mean_block=5, seed=0)
    assert weights.shape == (20, 50)
    np.testing.assert_array_equal(weights.sum(axis=1), 50)


def test_reality_check_rejects_the_luckiest_of_many_and_keeps_real_edge() -> None:
    trials = noise(60, 2)
    best = int(np.argmax(trials.mean(axis=1)))
    assert reality_check(trials[best], trials, GatePolicy(), seed=0)["p_value"] > 0.1
    edge = np.random.default_rng(3).normal(0.002, 0.01, DAYS)
    with_edge = np.vstack([trials, edge])
    assert reality_check(edge, with_edge, GatePolicy(), seed=0)["p_value"] < 0.01


def test_reality_check_false_alarm_rate_is_near_alpha() -> None:
    policy = GatePolicy(bootstrap_samples=200)
    alarms = 0
    for seed in range(30):
        trials = noise(20, 100 + seed)
        best = trials[int(np.argmax(trials.mean(axis=1)))]
        alarms += reality_check(best, trials, policy, seed)["p_value"] <= 0.05
    assert alarms <= 4


def test_structural_checks_name_each_failure() -> None:
    assert all(c["passed"] for c in structural_checks(report(), GatePolicy()))
    bad = report(
        trades={"count": 5, "win_rate": 0.5},
        benchmark={"sharpe": 1.5},
        cost_sensitivity={"1x": 1.2, "2x": -0.1, "3x": -0.4},
    )
    failed = {c["name"] for c in structural_checks(bad, GatePolicy()) if not c["passed"]}
    assert failed == {"enough_trades", "beats_buy_and_hold", "survives_higher_costs"}


def test_gate_passes_real_edge_and_explains_rejections() -> None:
    trials = {f"t{i}": r for i, r in enumerate(noise(30, 4))}
    trials["good"] = np.random.default_rng(5).normal(0.002, 0.01, DAYS)
    passed = gate(report(), "good", trials, seed=0)
    assert passed["passed"], passed["reasons"]

    lucky = max(trials, key=lambda k: trials[k].mean() if k != "good" else -1)
    del trials["good"]
    failed = gate(report(), lucky, trials, seed=0)
    assert not failed["passed"]
    assert any("luckiest" in reason for reason in failed["reasons"])
    assert failed["deflated_sharpe"]["n_trials"] == 30


def test_trials_come_from_every_run_on_the_snapshot_once(tmp_path: Path) -> None:
    def backtest_event(run: str, snapshot: str, key: str) -> None:
        result = {"daily_returns": [0.0, 0.01], "benchmark_returns": [0.01, 0.01], "exposure": 0.5}
        payload = {"snapshot": snapshot, "key": key, "result": result}
        ledger.append(run, "backtest", payload)

    with Ledger(tmp_path / "ledger.db") as ledger:
        backtest_event("r1", "snap", "a")
        backtest_event("r2", "snap", "a")
        backtest_event("r2", "snap", "b")
        backtest_event("r3", "other", "c")
        trials = trials_from_ledger(ledger, "snap")
    assert sorted(trials) == ["a", "b"]
    np.testing.assert_allclose(trials["a"], [-0.005, 0.005])


@pytest.mark.parametrize("n_trials", [1, 10])
def test_flat_returns_never_pass(n_trials: int) -> None:
    assert deflated_sharpe(np.zeros(DAYS), n_trials)["probability"] == 0


def test_being_invested_in_a_rising_market_is_not_edge() -> None:
    rng = np.random.default_rng(6)
    market = rng.normal(0.001, 0.01, DAYS)
    tracker = {"daily_returns": 0.9 * market, "benchmark_returns": market, "exposure": 0.9}
    timer = {
        "daily_returns": np.where(market > 0, market, 0),
        "benchmark_returns": market,
        "exposure": 0.5,
    }
    np.testing.assert_allclose(active_returns(tracker), 0, atol=1e-12)
    assert active_returns(timer).mean() > 0.003
