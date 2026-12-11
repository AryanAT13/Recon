"""Dimensionless, anonymized statistics the Harvester may request about the development window."""

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from recon.evaluator.market import Market, rounded

TRADING_DAYS = 252


def _summary(values: pd.Series) -> dict[str, float | None]:
    return {
        "mean": rounded(values.mean()),
        "median": rounded(values.median()),
        "min": rounded(values.min()),
        "max": rounded(values.max()),
        "share_positive": rounded((values > 0).mean()),
    }


def universe_summary(market: Market) -> dict[str, Any]:
    return {
        "n_assets": market.close.shape[1],
        "n_days": len(market.close),
        "labels": list(market.close),
    }


def volatility_profile(market: Market) -> dict[str, Any]:
    vol = market.returns.std() * math.sqrt(TRADING_DAYS)
    clustering = market.returns.abs().apply(lambda s: s.autocorr(1))
    return {
        "annualized_vol": {label: rounded(v) for label, v in vol.items()},
        "annualized_vol_summary": _summary(vol),
        "abs_return_autocorr_lag1": _summary(clustering),
    }


def return_autocorrelation(market: Market, horizons: Sequence[int] = (1, 5, 20)) -> dict[str, Any]:
    """Lag-1 autocorrelation of non-overlapping h-day returns; positive means continuation."""
    if not 1 <= len(horizons) <= 5 or any(not 1 <= h <= 60 for h in horizons):
        raise ValueError("horizons: 1-5 values, each between 1 and 60 days")
    result = {}
    for h in horizons:
        blocks = market.returns.groupby(np.arange(len(market.returns)) // h).sum()
        result[f"{h}d"] = _summary(blocks.apply(lambda s: s.autocorr(1)))
    return result


def correlation_structure(market: Market) -> dict[str, Any]:
    corr = market.returns.corr().to_numpy()
    off_diagonal = pd.Series(corr[~np.eye(len(corr), dtype=bool)])
    eigenvalues = np.linalg.eigvalsh(corr)
    return {
        "pairwise_corr": _summary(off_diagonal),
        "first_component_share": rounded(eigenvalues[-1] / eigenvalues.sum()),
    }


def market_regimes(market: Market, segments: int = 4) -> dict[str, Any]:
    """Equal-weight basket behaviour across consecutive, equal-length stretches of the window."""
    if not 2 <= segments <= 8:
        raise ValueError("segments must be between 2 and 8")
    basket = market.close.pct_change().iloc[1:].mean(axis=1)
    rows = []
    for positions in np.array_split(np.arange(len(basket)), segments):
        chunk = basket.iloc[positions]
        wealth = (1 + chunk).cumprod()
        rows.append(
            {
                "day_start": int(chunk.index[0]),
                "day_end": int(chunk.index[-1]),
                "annualized_return": rounded(wealth.iloc[-1] ** (TRADING_DAYS / len(chunk)) - 1),
                "annualized_vol": rounded(chunk.std() * math.sqrt(TRADING_DAYS)),
                "max_drawdown": rounded((wealth / wealth.cummax() - 1).min()),
            }
        )
    return {"segments": rows}


def volume_profile(market: Market) -> dict[str, Any]:
    volume = market.volume.replace(0, np.nan)
    ratio = (volume / volume.rolling(20).mean()).iloc[1:]
    abs_returns = market.returns.abs()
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
