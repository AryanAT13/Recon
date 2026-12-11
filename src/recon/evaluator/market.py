import math
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

from recon.anonymize import Anonymizer

FIELDS = ("open", "high", "low", "close", "volume")


def rounded(x: Any, digits: int = 4) -> float | None:
    value = float(x)
    return round(value, digits) if math.isfinite(value) else None


@dataclass(frozen=True)
class Market:
    """Wide OHLCV frames: rows are day counts from 0, columns are anonymous asset labels."""

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    cache: dict[Any, pd.DataFrame] = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def from_prices(cls, prices: pd.DataFrame, anonymizer: Anonymizer) -> "Market":
        def wide(column: str) -> pd.DataFrame:
            frame = prices.pivot(index="date", columns="ticker", values=column)
            frame = frame.rename(columns=anonymizer.label).sort_index(axis=1)
            return frame.reset_index(drop=True).rename_axis(index=None, columns=None)

        return cls(
            open=wide("open"),
            high=wide("high"),
            low=wide("low"),
            close=wide("close"),
            volume=wide("volume"),
        )

    @property
    def labels(self) -> list[str]:
        return list(self.close.columns)

    @property
    def n_days(self) -> int:
        return len(self.close)

    @cached_property
    def returns(self) -> pd.DataFrame:
        """Daily log returns, starting at day 1."""
        return self.close.transform(np.log).diff().iloc[1:]

    def truncate(self, n_days: int) -> "Market":
        return replace(self, **{f: getattr(self, f).iloc[:n_days] for f in FIELDS}, cache={})

    def with_noise_after(self, day: int, rng: np.random.Generator) -> "Market":
        """Same history up to `day`, then an unrelated random walk."""
        n, k = self.n_days - day - 1, self.close.shape[1]
        last_close = self.close.iloc[day].to_numpy()
        close = last_close * np.exp(np.cumsum(rng.normal(0, 0.02, (n, k)), axis=0))
        open_ = close * np.exp(rng.normal(0, 0.005, (n, k)))
        spread = 1 + np.abs(rng.normal(0, 0.01, (n, k)))
        noise = {
            "open": open_,
            "high": np.maximum(open_, close) * spread,
            "low": np.minimum(open_, close) / spread,
            "close": close,
            "volume": self.volume.iloc[day].to_numpy() * np.exp(rng.normal(0, 0.5, (n, k))),
        }
        frames = {}
        for f in FIELDS:
            frame = getattr(self, f).copy()
            frame.iloc[day + 1 :] = noise[f]
            frames[f] = frame
        return replace(self, **frames, cache={})
