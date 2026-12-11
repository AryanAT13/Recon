from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import UNIVERSE, make_prices

from recon.anonymize import Anonymizer
from recon.data.manifest import Manifest, WindowFractions
from recon.data.snapshot import freeze, load_prices
from recon.data.worlds import make_world, reference_strategy, synthesize
from recon.evaluator.backtest import backtest
from recon.evaluator.market import Market


@pytest.fixture
def base(home: Path) -> Manifest:
    return freeze(
        make_prices(n_days=2000, seed=5),
        name="base",
        universe=UNIVERSE,
        windows=WindowFractions(),
        kind="synthetic",
        source="test",
        home=home,
    )


def _close_to_close(prices: pd.DataFrame) -> np.ndarray:
    close = prices.pivot(index="date", columns="ticker", values="close").to_numpy()
    return np.diff(np.log(close), axis=0)


def _lag1_autocorr(r: np.ndarray) -> float:
    return float(np.mean([np.corrcoef(col[1:], col[:-1])[0, 1] for col in r.T]))


def test_null_world_scrambles_time_and_removes_drift(home: Path, base: Manifest) -> None:
    trending = synthesize(load_prices(home, base.id, "dev"), seed=1, beta=0.3)
    assert _lag1_autocorr(_close_to_close(trending)) > 0.04
    null = synthesize(trending, seed=2)
    r = _close_to_close(null)
    assert abs(_lag1_autocorr(r)) < 0.03
    assert np.abs(r.mean(axis=0)).max() < 1e-3


def test_null_world_keeps_each_days_moves_intact(home: Path, base: Manifest) -> None:
    dev = load_prices(home, base.id, "dev")
    world = synthesize(dev, seed=3)
    original = np.sort(_close_to_close(dev), axis=0)
    shuffled = _close_to_close(world)
    first = np.log(world.pivot(index="date", columns="ticker", values="close").to_numpy()[0] / 100)
    shuffled = np.vstack([first, shuffled])
    drift = original.mean(axis=0) - shuffled.mean(axis=0)
    np.testing.assert_allclose(np.sort(shuffled, axis=0) + drift, original, atol=1e-9)


def test_reference_strategy_strengthens_with_planted_signal(home: Path, base: Manifest) -> None:
    dev = load_prices(home, base.id, "dev")
    sharpes = []
    for beta in (0.0, 0.15, 0.3):
        prices = synthesize(dev, seed=4, beta=beta)
        market = Market.from_prices(prices, Anonymizer(sorted(prices["ticker"].unique()), 0))
        sharpes.append(backtest(reference_strategy(), market)["metrics"]["sharpe"])
    assert sharpes[0] < sharpes[1] < sharpes[2]
    assert sharpes[2] > 1


def test_make_world_is_reproducible_and_labelled(home: Path, base: Manifest) -> None:
    first = make_world(home, base.id, seed=7, beta=0.2)
    assert make_world(home, base.id, seed=7, beta=0.2).id == first.id
    assert make_world(home, base.id, seed=8, beta=0.2).id != first.id
    assert first.name == "base-planted-b020-k5-s7" and first.kind == "synthetic"
    assert first.world == {"base": base.id, "seed": 7, "beta": 0.2, "lookback": 5}
    assert first.n_days == int(base.n_days * 0.7) - 1
    assert all(t.startswith("SYN") for t in first.tickers)
