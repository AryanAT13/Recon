from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from recon.data.manifest import Manifest, WindowFractions
from recon.data.snapshot import freeze
from recon.evaluator.market import Market

UNIVERSE = {
    "AAPL": ["Apple"],
    "MSFT": ["Microsoft"],
    "JPM": ["JPMorgan"],
    "XOM": ["Exxon"],
    "KO": ["Coca-Cola"],
    "V": ["Visa"],
}


def make_prices(n_days: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", periods=n_days)
    frames = []
    for ticker in UNIVERSE:
        close = 50 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n_days)))
        open_ = close * np.exp(rng.normal(0, 0.003, n_days))
        spread = np.abs(rng.normal(0, 0.004, n_days))
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": ticker,
                    "open": open_,
                    "high": np.maximum(open_, close) * (1 + spread),
                    "low": np.minimum(open_, close) * (1 - spread),
                    "close": close,
                    "volume": rng.lognormal(14, 0.3, n_days),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def make_market(
    close: np.ndarray, open_: np.ndarray | None = None, volume: np.ndarray | None = None
) -> Market:
    """Wide test market from arrays shaped (days, assets); highs and lows hug open and close."""
    close = np.asarray(close, dtype=float)
    open_ = close if open_ is None else np.asarray(open_, dtype=float)
    volume = np.full(close.shape, 1e6) if volume is None else np.asarray(volume, dtype=float)
    labels = [f"A{i:02d}" for i in range(1, close.shape[1] + 1)]

    def frame(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, columns=labels)

    return Market(
        open=frame(open_),
        high=frame(np.maximum(open_, close)),
        low=frame(np.minimum(open_, close)),
        close=frame(close),
        volume=frame(volume),
    )


@pytest.fixture
def home(tmp_path: Path) -> Path:
    return tmp_path / "var"


@pytest.fixture
def snapshot(home: Path) -> Manifest:
    return freeze(
        make_prices(),
        name="test",
        universe=UNIVERSE,
        windows=WindowFractions(),
        kind="synthetic",
        source="test fixture",
        home=home,
    )
