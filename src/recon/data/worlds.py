"""Synthetic markets where the truth is known by construction."""

from pathlib import Path

import numpy as np
import pandas as pd

from recon.config import derive_seed
from recon.data.manifest import Manifest, WindowFractions, read_manifest
from recon.data.snapshot import freeze, load_prices
from recon.strategy.language import Strategy

START_CLOSE = 100.0


def _components(prices: pd.DataFrame) -> tuple[pd.DatetimeIndex, dict[str, np.ndarray]]:
    """Split each day into overnight gap, intraday move, wick sizes and volume (log terms)."""
    wide = {
        f: prices.pivot(index="date", columns="ticker", values=f).to_numpy()
        for f in ("open", "high", "low", "close", "volume")
    }
    o, h, low, c = wide["open"], wide["high"], wide["low"], wide["close"]
    dates = pd.DatetimeIndex(sorted(prices["date"].unique()))
    return dates[1:], {
        "gap": np.log(o[1:] / c[:-1]),
        "intraday": np.log(c[1:] / o[1:]),
        "up": np.log(h / np.maximum(o, c))[1:],
        "down": np.log(np.minimum(o, c) / low)[1:],
        "volume": wide["volume"][1:],
    }


def _assemble(dates: pd.DatetimeIndex, parts: dict[str, np.ndarray]) -> pd.DataFrame:
    close = START_CLOSE * np.exp(np.cumsum(parts["gap"] + parts["intraday"], axis=0))
    open_ = close * np.exp(-parts["intraday"])
    tickers = [f"SYN{i:02d}" for i in range(1, close.shape[1] + 1)]
    columns = {
        "open": open_,
        "high": np.maximum(open_, close) * np.exp(parts["up"]),
        "low": np.minimum(open_, close) * np.exp(-parts["down"]),
        "close": close,
        "volume": parts["volume"],
    }
    frames = [
        pd.DataFrame({"date": dates, "ticker": t, **{f: v[:, i] for f, v in columns.items()}})
        for i, t in enumerate(tickers)
    ]
    return pd.concat(frames, ignore_index=True)


def synthesize(base: pd.DataFrame, seed: int, beta: float = 0.0, lookback: int = 5) -> pd.DataFrame:
    """Shuffle days and remove drift (null world); beta > 0 plants momentum in intraday moves."""
    dates, parts = _components(base)
    order = np.random.default_rng(derive_seed(seed, "world")).permutation(len(dates))
    parts = {name: values[order] for name, values in parts.items()}
    parts["intraday"] -= (parts["gap"] + parts["intraday"]).mean(axis=0)
    if beta:
        returns = parts["gap"] + parts["intraday"]
        for t in range(lookback, len(dates)):
            bump = beta * returns[t - lookback : t].mean(axis=0)
            parts["intraday"][t] += bump
            returns[t] += bump
    return _assemble(dates, parts)


def make_world(
    home: Path, base_id: str, seed: int, beta: float = 0.0, lookback: int = 5
) -> Manifest:
    """Freeze a synthetic world built only from the base snapshot's development window."""
    base = read_manifest(home, base_id)
    kind = f"planted-b{round(beta * 100):03d}-k{lookback}" if beta else "null"
    prices = synthesize(load_prices(home, base_id, "dev"), seed, beta, lookback)
    tickers = sorted(prices["ticker"].unique())
    return freeze(
        prices,
        name=f"{base.name}-{kind}-s{seed}",
        universe={t: [] for t in tickers},
        windows=WindowFractions(),
        kind="synthetic",
        source=f"synthesized from the dev window of {base_id}",
        home=home,
        world={"base": base_id, "seed": seed, "beta": beta, "lookback": lookback},
    )


def reference_strategy(lookback: int = 5) -> Strategy:
    """The rule that exploits a planted-momentum world."""
    momentum = {"ind": "momentum", "window": lookback}
    return Strategy.model_validate(
        {
            "family": "trend",
            "entry": {"op": "gt", "left": momentum, "right": 0},
            "exit": {"op": "lt", "left": momentum, "right": 0},
        }
    )
