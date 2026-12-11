from typing import Any

import numpy as np
import pytest
from conftest import make_market

from recon.evaluator.backtest import COST_RATE, Trade, backtest, buy_and_hold, simulate
from recon.strategy.language import Strategy

MOM1 = {"ind": "momentum", "window": 1}
UP = {"op": "gt", "left": MOM1, "right": 0}
DOWN = {"op": "lt", "left": MOM1, "right": 0}


def make(**fields: Any) -> Strategy:
    return Strategy.model_validate({"family": "trend", "entry": UP} | fields)


def test_signals_trade_at_next_open_and_book_overnight_and_intraday_moves() -> None:
    close = np.array([10, 11, 12, 11, 10, 11.0])[:, None]
    open_ = np.array([10, 10.5, 11.5, 11.8, 10.5, 10.2])[:, None]
    sim = simulate(make(exit=DOWN), make_market(close, open_))
    # up at close 1 -> buy open 2; down at close 3 -> sell open 4
    np.testing.assert_allclose(sim.gross, [0, 0, 12 / 11.5 - 1, 11 / 12 - 1, 10.5 / 11 - 1, 0])
    np.testing.assert_allclose(sim.turnover, [0, 0, 1, 0, 1, 0])
    assert sim.trades == [Trade("A01", 2, 4, pytest.approx(10.5 / 11.5 - 1), True)]


def test_costs_are_always_charged() -> None:
    close = np.array([10, 11, 12, 11, 10, 11.0])[:, None]
    open_ = np.array([10, 10.5, 11.5, 11.8, 10.5, 10.2])[:, None]
    result = backtest(make(exit=DOWN), make_market(close, open_))
    assert result["daily_returns"][2] == pytest.approx(12 / 11.5 - 1 - COST_RATE)
    assert result["daily_returns"][4] == pytest.approx(10.5 / 11 - 1 - COST_RATE)


def test_stop_loss_triggers_at_close_and_exits_next_open() -> None:
    close = np.array([10, 11, 11, 9, 9, 9.0])[:, None]
    open_ = np.array([10, 10.5, 11, 10.8, 8.5, 9])[:, None]
    sim = simulate(make(stop_loss=0.1), make_market(close, open_))
    assert sim.trades == [Trade("A01", 2, 4, pytest.approx(8.5 / 11 - 1), True)]


def test_holding_limit_forces_exit() -> None:
    close = np.arange(10, 17, dtype=float)[:, None]
    sim = simulate(make(max_holding_days=2), make_market(close))
    assert [(t.entry_day, t.exit_day, t.closed) for t in sim.trades] == [
        (2, 4, True),
        (5, 6, False),
    ]


def test_basket_and_position_size_set_weights() -> None:
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (50, 2)), axis=0))
    m = make_market(close)
    full = simulate(make(max_holding_days=250, basket=["A01"]), m)
    half = simulate(make(max_holding_days=250, basket=["A01"], position_size=0.5), m)
    np.testing.assert_allclose(half.gross, 0.5 * full.gross)
    assert {t.asset for t in full.trades} <= {"A01"}


def test_no_trading_before_start() -> None:
    close = np.arange(10, 30, dtype=float)[:, None]
    sim = simulate(make(max_holding_days=3), make_market(close), start=8)
    assert sim.turnover[:9].sum() == 0 and sim.trades[0].entry_day == 9


def test_always_invested_strategy_matches_buy_and_hold() -> None:
    rng = np.random.default_rng(2)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (300, 3)), axis=0))
    open_ = close * np.exp(rng.normal(0, 0.003, close.shape))
    m = make_market(close, open_)
    always = make(
        entry={"op": "gt", "left": {"ind": "volume_ratio", "window": 2}, "right": 0},
        exit={"op": "lt", "left": {"ind": "volume_ratio", "window": 2}, "right": 0},
    )
    sim = simulate(always, m)
    net = sim.gross[2:] - COST_RATE * sim.turnover[2:]
    np.testing.assert_allclose(net, buy_and_hold(always, m, start=2))


def test_report_contains_stability_cost_and_concentration_measures() -> None:
    rng = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, (600, 4)), axis=0))
    result = backtest(make(exit=DOWN), make_market(close))
    sensitivity = result["cost_sensitivity"]
    assert sensitivity["1x"] > sensitivity["2x"] > sensitivity["3x"]
    assert len(result["yearly"]) == 2 and len(result["daily_returns"]) == 600
    assert 0 < result["concentration"]["top3_gain_share"] <= 1
    assert result["trades"]["count"] > 50
