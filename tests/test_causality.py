import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from conftest import make_market

from recon.evaluator import indicators
from recon.evaluator.causality import check_causality, cut_points
from recon.evaluator.market import Market
from recon.strategy.compiler import compile_strategy
from recon.strategy.language import INDICATORS, Strategy
from recon.strategy.sample import sample_strategy


@pytest.fixture(scope="module")
def market() -> Market:
    rng = np.random.default_rng(0)
    close = 50 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, (700, 5)), axis=0))
    open_ = close * np.exp(rng.normal(0, 0.004, close.shape))
    return make_market(close, open_, volume=rng.lognormal(14, 0.3, close.shape))


def test_cut_points_include_early_and_late_days() -> None:
    assert cut_points(700) == [5, 20, 60, 120, 175, 250, 350, 525, 698]


def test_example_and_random_strategies_are_proven_causal(market: Market) -> None:
    examples = [p for p in Path("configs/strategies").glob("*.json") if "invalid" not in p.name]
    compiled = [compile_strategy(json.loads(p.read_text()), market.labels) for p in examples]
    rng = random.Random(1)
    compiled += [sample_strategy(rng, market.labels) for _ in range(40)]
    everything = list(INDICATORS)
    compiled += [sample_strategy(rng, market.labels, everything) for _ in range(20)]
    assert any("learned" in c.description for c in compiled)
    for c in compiled:
        report = check_causality(c.strategy, market, seed=1)
        assert report["passed"], (c.description, report["violations"])


def _log_returns(m: Market) -> pd.DataFrame:
    return m.close.transform(np.log).diff()


LOOKAHEAD_BUGS: dict[str, tuple[str, Callable[..., pd.DataFrame], Any]] = {
    "centered_window": ("sma", lambda m, w: m.close.rolling(w, center=True).mean(), "price"),
    "negative_shift": ("sma", lambda m, w: m.close.rolling(w).mean().shift(-1), "price"),
    "backfilled_warmup": ("sma", lambda m, w: m.close.rolling(w).mean().bfill(), "price"),
    "reversed_ema": ("ema", lambda m, w: m.close[::-1].ewm(span=w).mean()[::-1], "price"),
    "future_high": ("highest", lambda m, w: m.high[::-1].rolling(w).max()[::-1], "price"),
    "next_open_as_close": ("close", lambda m: m.open.shift(-1), "price"),
    "future_momentum": ("momentum", lambda m, w: m.close.shift(-w) / m.close - 1, 0.0),
    "full_sample_zscore": (
        "momentum",
        lambda m, w: (m.close - m.close.mean()) / m.close.std(),
        0.0,
    ),
    "rank_over_all_days": ("momentum", lambda m, w: m.close.rank(pct=True) - 0.5, 0.0),
    "full_sample_vol_scaling": (
        "volatility",
        lambda m, w: _log_returns(m).rolling(w).std() / _log_returns(m).std() * 0.2,
        0.2,
    ),
    "full_sample_volume_mean": ("volume_ratio", lambda m, w: m.volume / m.volume.mean(), 1.0),
    "global_range": (
        "range_position",
        lambda m, w: (m.close - m.low.min()) / (m.high.max() - m.low.min()),
        0.5,
    ),
    "har_full_sample_rescale": (
        "har_vol",
        lambda m: indicators.har_vol(m) * _log_returns(m).std() / _log_returns(m).std().mean(),
        0.2,
    ),
}


def _probe(name: str, right: Any) -> Strategy:
    window = None if name in ("close", "har_vol") else 10
    left = {"ind": name} if window is None else {"ind": name, "window": window}
    if right == "price":
        right = {"ind": "lowest" if name != "lowest" else "highest", "window": 30}
    return Strategy.model_validate(
        {
            "family": "trend",
            "entry": {"op": "gt", "left": left, "right": right},
            "max_holding_days": 5,
        }
    )


def test_ml_forecast_trained_on_unseen_outcomes_is_caught(
    market: Market, monkeypatch: pytest.MonkeyPatch
) -> None:
    strategy = _probe("ml_forecast", 0.0)
    assert check_causality(strategy, market, seed=1)["passed"]
    monkeypatch.setattr(indicators, "last_known_row", lambda day, horizon: day)
    report = check_causality(strategy, market.truncate(market.n_days), seed=1)
    assert not report["passed"] and report["violations"]


@pytest.mark.parametrize("bug", LOOKAHEAD_BUGS, ids=str)
def test_every_injected_lookahead_bug_is_caught(
    bug: str, market: Market, monkeypatch: pytest.MonkeyPatch
) -> None:
    name, buggy, right = LOOKAHEAD_BUGS[bug]
    strategy = _probe(name, right)
    assert check_causality(strategy, market, seed=1)["passed"], "probe must pass before the bug"
    monkeypatch.setitem(indicators.FUNCTIONS, name, buggy)
    report = check_causality(strategy, market.truncate(market.n_days), seed=1)
    assert not report["passed"] and report["violations"]
