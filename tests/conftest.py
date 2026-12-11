from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from recon.data.manifest import Manifest, WindowFractions
from recon.data.snapshot import freeze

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
