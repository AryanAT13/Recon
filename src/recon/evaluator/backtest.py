"""Daily-bar simulator. A signal formed at one day's close trades at the next day's open."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from recon.evaluator.indicators import compute, signal
from recon.evaluator.market import Market, rounded
from recon.strategy.language import ATR_STOP, Strategy

COST_RATE = 0.001
COST_MULTIPLIERS = (1, 2, 3)
YEAR = 252


@dataclass(frozen=True)
class Trade:
    asset: str
    entry_day: int
    exit_day: int
    ret: float
    closed: bool


@dataclass(frozen=True)
class Simulation:
    gross: np.ndarray
    turnover: np.ndarray
    exposure: np.ndarray
    asset_pnl: dict[str, float]
    trades: list[Trade]


def _basket(strategy: Strategy, m: Market) -> list[int]:
    if strategy.basket == "all":
        return list(range(len(m.labels)))
    return [m.labels.index(label) for label in strategy.basket]


def simulate(strategy: Strategy, m: Market, start: int = 0) -> Simulation:
    """Trades only from `start` onwards; earlier rows serve as indicator warm-up."""
    cols = _basket(strategy, m)
    labels = [m.labels[c] for c in cols]
    opens, closes = m.open.to_numpy()[:, cols], m.close.to_numpy()[:, cols]
    entries = signal(m, strategy.entry)[:, cols]
    exits = signal(m, strategy.exit)[:, cols]
    atr = compute(m, ATR_STOP).to_numpy()[:, cols] if strategy.atr_stop else None
    max_hold = strategy.max_holding_days or math.inf

    n, k = closes.shape
    weight = strategy.position_size / k
    held = np.zeros(k, dtype=bool)
    buy, sell = np.zeros(k, dtype=bool), np.zeros(k, dtype=bool)
    entry_price, entry_day, stop = np.ones(k), np.zeros(k, dtype=int), np.full(k, -np.inf)
    gross, turnover, exposure = np.zeros(n), np.zeros(n), np.zeros(n)
    pnl = np.zeros(k)
    trades: list[Trade] = []

    for t in range(start, n):
        overnight = np.where(held, opens[t] / closes[t - 1] - 1, 0.0) if t > 0 else np.zeros(k)
        for i in np.flatnonzero(sell):
            trades.append(
                Trade(labels[i], int(entry_day[i]), t, opens[t, i] / entry_price[i] - 1, True)
            )
        if buy.any():
            entry_price[buy], entry_day[buy] = opens[t, buy], t
            levels = np.full(int(buy.sum()), -np.inf)
            if strategy.stop_loss:
                levels = np.fmax(levels, opens[t, buy] * (1 - strategy.stop_loss))
            if atr is not None and strategy.atr_stop:
                levels = np.fmax(levels, opens[t, buy] * (1 - strategy.atr_stop * atr[t - 1, buy]))
            stop[buy] = levels
        held = (held & ~sell) | buy
        turnover[t] = weight * (buy.sum() + sell.sum())

        intraday = np.where(held, closes[t] / opens[t] - 1, 0.0)
        asset_returns = (1 + overnight) * (1 + intraday) - 1
        gross[t] = weight * asset_returns.sum()
        pnl += weight * asset_returns
        exposure[t] = weight * held.sum()

        days_held = t - entry_day + 1
        sell = held & (exits[t] | (closes[t] <= stop) | (days_held >= max_hold))
        buy = ~held & entries[t]

    for i in np.flatnonzero(held):
        trades.append(
            Trade(labels[i], int(entry_day[i]), n - 1, closes[-1, i] / entry_price[i] - 1, False)
        )
    return Simulation(gross, turnover, exposure, dict(zip(labels, pnl, strict=True)), trades)


def buy_and_hold(strategy: Strategy, m: Market, start: int = 0) -> np.ndarray:
    """Every basket asset held from the first open, under the same equal-weight accounting."""
    cols = _basket(strategy, m)
    opens, closes = m.open.to_numpy()[start:, cols], m.close.to_numpy()[start:, cols]
    first_day = closes[:1] / opens[:1] - 1
    returns = np.vstack([first_day, closes[1:] / closes[:-1] - 1]).mean(axis=1)
    returns[0] -= COST_RATE
    return returns


def performance(returns: np.ndarray) -> dict[str, float | None]:
    wealth = np.cumprod(1 + returns)
    std = returns.std(ddof=1) if len(returns) > 1 else 0.0
    return {
        "total_return": rounded(wealth[-1] - 1),
        "ann_return": rounded(wealth[-1] ** (YEAR / len(returns)) - 1),
        "ann_vol": rounded(std * math.sqrt(YEAR)),
        "sharpe": rounded(returns.mean() / std * math.sqrt(YEAR)) if std > 0 else None,
        "max_drawdown": rounded((wealth / np.maximum.accumulate(wealth) - 1).min()),
    }


def backtest(strategy: Strategy, m: Market, start: int = 0) -> dict[str, Any]:
    sim = simulate(strategy, m, start)
    gross, turnover = sim.gross[start:], sim.turnover[start:]
    net = gross - COST_RATE * turnover
    benchmark = buy_and_hold(strategy, m, start)
    years = np.array_split(net, max(1, round(len(net) / YEAR)))
    yearly = [
        {"year": i + 1, "return": rounded(np.prod(1 + y) - 1), "sharpe": performance(y)["sharpe"]}
        for i, y in enumerate(years)
    ]
    gains = sorted((max(v, 0.0) for v in sim.asset_pnl.values()), reverse=True)
    closed = [t for t in sim.trades if t.closed]
    return {
        "days": len(net),
        "metrics": performance(net),
        "benchmark": performance(benchmark),
        "trades": {
            "count": len(sim.trades),
            "win_rate": rounded(np.mean([t.ret > 0 for t in closed])) if closed else None,
            "avg_holding_days": (
                rounded(np.mean([t.exit_day - t.entry_day for t in closed])) if closed else None
            ),
        },
        "exposure": rounded(sim.exposure[start:].mean()),
        "annual_turnover": rounded(turnover.sum() / len(net) * YEAR),
        "yearly": yearly,
        "share_positive_years": rounded(np.mean([(y["return"] or 0) > 0 for y in yearly])),
        "cost_sensitivity": {
            f"{c}x": performance(gross - c * COST_RATE * turnover)["sharpe"]
            for c in COST_MULTIPLIERS
        },
        "concentration": {
            "top3_gain_share": rounded(sum(gains[:3]) / sum(gains)) if sum(gains) > 0 else None,
            "assets_traded": len({t.asset for t in sim.trades}),
        },
        "daily_returns": [rounded(r, 8) for r in net],
        "benchmark_returns": [rounded(r, 8) for r in benchmark],
    }
