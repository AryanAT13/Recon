"""Dimensionless, anonymized statistics the Harvester may request about the development window."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

from recon.anonymize import Anonymizer

TRADING_DAYS = 252


def _r(x: Any) -> float | None:
    value = float(x)
    return round(value, 4) if math.isfinite(value) else None


def _summary(values: pd.Series) -> dict[str, float | None]:
    return {
        "mean": _r(values.mean()),
        "median": _r(values.median()),
        "min": _r(values.min()),
        "max": _r(values.max()),
        "share_positive": _r((values > 0).mean()),
    }


@dataclass(frozen=True)
class Panel:
    """Wide close and volume frames: rows are day counts from 0, columns are anonymous labels."""

    close: pd.DataFrame
    volume: pd.DataFrame

    @classmethod
    def from_prices(cls, prices: pd.DataFrame, anonymizer: Anonymizer) -> "Panel":
        def wide(column: str) -> pd.DataFrame:
            frame = prices.pivot(index="date", columns="ticker", values=column)
            frame = frame.rename(columns=anonymizer.label).sort_index(axis=1)
            return frame.reset_index(drop=True).rename_axis(index=None, columns=None)

        return cls(close=wide("close"), volume=wide("volume"))

    @cached_property
    def returns(self) -> pd.DataFrame:
        return self.close.transform(np.log).diff().iloc[1:]


def universe_summary(panel: Panel) -> dict[str, Any]:
    return {
        "n_assets": panel.close.shape[1],
        "n_days": len(panel.close),
        "labels": list(panel.close),
    }


def volatility_profile(panel: Panel) -> dict[str, Any]:
    vol = panel.returns.std() * math.sqrt(TRADING_DAYS)
    clustering = panel.returns.abs().apply(lambda s: s.autocorr(1))
    return {
        "annualized_vol": {label: _r(v) for label, v in vol.items()},
        "annualized_vol_summary": _summary(vol),
        "abs_return_autocorr_lag1": _summary(clustering),
    }


def return_autocorrelation(panel: Panel, horizons: Sequence[int] = (1, 5, 20)) -> dict[str, Any]:
    """Lag-1 autocorrelation of non-overlapping h-day returns; positive means continuation."""
    if not 1 <= len(horizons) <= 5 or any(not 1 <= h <= 60 for h in horizons):
        raise ValueError("horizons: 1-5 values, each between 1 and 60 days")
    result = {}
    for h in horizons:
        blocks = panel.returns.groupby(np.arange(len(panel.returns)) // h).sum()
        result[f"{h}d"] = _summary(blocks.apply(lambda s: s.autocorr(1)))
    return result


def correlation_structure(panel: Panel) -> dict[str, Any]:
    corr = panel.returns.corr().to_numpy()
    off_diagonal = pd.Series(corr[~np.eye(len(corr), dtype=bool)])
    eigenvalues = np.linalg.eigvalsh(corr)
    return {
        "pairwise_corr": _summary(off_diagonal),
        "first_component_share": _r(eigenvalues[-1] / eigenvalues.sum()),
    }


def market_regimes(panel: Panel, segments: int = 4) -> dict[str, Any]:
    """Equal-weight basket behaviour across consecutive, equal-length stretches of the window."""
    if not 2 <= segments <= 8:
        raise ValueError("segments must be between 2 and 8")
    market = panel.close.pct_change().iloc[1:].mean(axis=1)
    rows = []
    for positions in np.array_split(np.arange(len(market)), segments):
        chunk = market.iloc[positions]
        wealth = (1 + chunk).cumprod()
        rows.append(
            {
                "day_start": int(chunk.index[0]),
                "day_end": int(chunk.index[-1]),
                "annualized_return": _r(wealth.iloc[-1] ** (TRADING_DAYS / len(chunk)) - 1),
                "annualized_vol": _r(chunk.std() * math.sqrt(TRADING_DAYS)),
                "max_drawdown": _r((wealth / wealth.cummax() - 1).min()),
            }
        )
    return {"segments": rows}


def volume_profile(panel: Panel) -> dict[str, Any]:
    volume = panel.volume.replace(0, np.nan)
    ratio = (volume / volume.rolling(20).mean()).iloc[1:]
    abs_returns = panel.returns.abs()
    return {
        "abs_return_vs_volume_ratio_corr": _summary(abs_returns.corrwith(ratio)),
        "log_volume_ratio_autocorr_lag1": _summary(
            ratio.transform(np.log).apply(lambda s: s.autocorr(1))
        ),
        "share_days_volume_ratio_above_2": _summary((ratio > 2).mean()),
    }


TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "universe_summary": universe_summary,
    "volatility_profile": volatility_profile,
    "return_autocorrelation": return_autocorrelation,
    "correlation_structure": correlation_structure,
    "market_regimes": market_regimes,
    "volume_profile": volume_profile,
}
