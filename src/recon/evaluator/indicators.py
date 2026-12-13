"""Indicator implementations. Every value on day t may depend only on data up to day t."""

import math
from collections.abc import Callable

import numpy as np
import pandas as pd

from recon.evaluator.market import Market
from recon.strategy.language import Compare, Condition, Indicator, Logic, Not

TRADING_DAYS = 252
HAR_MIN_HISTORY = 252
HAR_REFIT_EVERY = 21
ML_MIN_HISTORY = 252
ML_TRAIN_DAYS = 504
ML_RIDGE = 0.01


def _log_returns(m: Market) -> pd.DataFrame:
    return m.close.transform(np.log).diff()


def _atr(m: Market, w: int) -> pd.DataFrame:
    prev_close = m.close.shift(1)
    ranges = [m.high - m.low, (m.high - prev_close).abs(), (m.low - prev_close).abs()]
    true_range = pd.concat(ranges).groupby(level=0).max()
    return true_range.rolling(w).mean() / m.close


def _range_position(m: Market, w: int) -> pd.DataFrame:
    low, high = m.low.rolling(w).min(), m.high.rolling(w).max()
    return (m.close - low) / (high - low)


def har_vol(m: Market) -> pd.DataFrame:
    """Annualized next-day volatility from a HAR model of squared returns, refit causally."""
    rv = (_log_returns(m) ** 2).to_numpy()
    n, k = rv.shape
    weekly = pd.DataFrame(rv).rolling(5).mean().to_numpy()
    monthly = pd.DataFrame(rv).rolling(22).mean().to_numpy()
    features = np.stack([np.ones_like(rv), rv, weekly, monthly], axis=-1)
    target = np.vstack([rv[1:], np.full((1, k), np.nan)])
    valid = np.isfinite(features).all(axis=-1) & np.isfinite(target)
    x = np.where(valid[..., None], features, 0.0)
    y = np.where(valid, target, 0.0)
    xtx = np.cumsum(np.einsum("tai,taj->taij", x, x), axis=0)
    xty = np.cumsum(x * y[..., None], axis=0)

    forecast = np.full((n, k), np.nan)
    for t in range(HAR_MIN_HISTORY, n, HAR_REFIT_EVERY):
        # pairs up to row t-1 have targets observed by day t's close
        beta = np.linalg.solve(xtx[t - 1] + 1e-12 * np.eye(4), xty[t - 1][..., None])[..., 0]
        block = slice(t, min(t + HAR_REFIT_EVERY, n))
        forecast[block] = np.einsum("tai,ai->ta", features[block], beta)
    vol = np.sqrt(np.clip(forecast, 0, None) * TRADING_DAYS)
    return pd.DataFrame(vol, index=m.close.index, columns=m.close.columns)


def _features(m: Market) -> np.ndarray:
    """Per asset and day: recent returns, volatility, volume and range position; shape (n, k, f)."""
    log_close = m.close.transform(np.log)
    columns = [log_close.diff(h) for h in (1, 5, 20, 60)]
    columns.append(_log_returns(m).rolling(20).std())
    columns.append((m.volume / m.volume.rolling(20).mean()).transform(np.log))
    columns.append(_range_position(m, 20))
    stacked = np.stack([c.to_numpy() for c in columns], axis=-1)
    return np.concatenate([np.ones(stacked.shape[:2] + (1,)), stacked], axis=-1)


def last_known_row(day: int, horizon: int) -> int:
    """The latest training row whose outcome close (row + horizon) is known at `day`'s close."""
    return day - horizon


def ml_forecast(m: Market, horizon: int) -> pd.DataFrame:
    """Walk-forward ridge forecast of each asset's log return over the next `horizon` days.

    Refit every 21 days on a fixed grid, pooled across assets, using only the last two years of
    rows whose outcome was already known at the refit day's close.
    """
    x = _features(m)
    n, k, f = x.shape
    log_close = m.close.transform(np.log).to_numpy()
    target = np.full((n, k), np.nan)
    target[:-horizon] = log_close[horizon:] - log_close[:-horizon]
    valid = np.isfinite(x).all(axis=-1) & np.isfinite(target)
    xs = np.where(valid[..., None], x, 0.0)
    ys = np.where(valid, target, 0.0)
    xtx = np.cumsum(np.einsum("tai,taj->tij", xs, xs), axis=0)
    xty = np.cumsum(np.einsum("tai,ta->ti", xs, ys), axis=0)
    penalty = np.eye(f)
    penalty[0, 0] = 0.0

    forecast = np.full((n, k), np.nan)
    for t in range(ML_MIN_HISTORY, n, HAR_REFIT_EVERY):
        last = last_known_row(t, horizon)
        first = max(last - ML_TRAIN_DAYS, -1)
        a = xtx[last] - (xtx[first] if first >= 0 else 0.0)
        b = xty[last] - (xty[first] if first >= 0 else 0.0)
        scale = np.trace(a) / f or 1.0
        beta = np.linalg.solve(a + ML_RIDGE * scale * penalty + 1e-12 * np.eye(f), b)
        block = slice(t, min(t + HAR_REFIT_EVERY, n))
        forecast[block] = x[block] @ beta
    return pd.DataFrame(forecast, index=m.close.index, columns=m.close.columns)


FUNCTIONS: dict[str, Callable[..., pd.DataFrame]] = {
    "close": lambda m: m.close,
    "sma": lambda m, w: m.close.rolling(w).mean(),
    "ema": lambda m, w: m.close.ewm(span=w, adjust=False, min_periods=w).mean(),
    "highest": lambda m, w: m.high.rolling(w).max().shift(1),
    "lowest": lambda m, w: m.low.rolling(w).min().shift(1),
    "momentum": lambda m, w: m.close / m.close.shift(w) - 1,
    "range_position": _range_position,
    "volume_ratio": lambda m, w: m.volume / m.volume.rolling(w).mean(),
    "volatility": lambda m, w: _log_returns(m).rolling(w).std() * math.sqrt(TRADING_DAYS),
    "har_vol": har_vol,
    "atr": _atr,
    "ml_forecast": ml_forecast,
}


def compute(m: Market, indicator: Indicator) -> pd.DataFrame:
    if indicator not in m.cache:
        fn = FUNCTIONS[indicator.ind]
        args = () if indicator.window is None else (indicator.window,)
        m.cache[indicator] = fn(m, *args)
    return m.cache[indicator]


def _operand(m: Market, operand: Indicator | float) -> np.ndarray | float:
    return compute(m, operand).to_numpy() if isinstance(operand, Indicator) else operand


def truth(m: Market, condition: Condition) -> np.ndarray:
    """1.0 true, 0.0 false, NaN unknown (indicator warm-up); shape days x assets."""
    match condition:
        case Compare():
            left, right = _operand(m, condition.left), _operand(m, condition.right)
            if condition.op in ("lt", "crosses_below"):
                left, right = right, left
            shape = (m.n_days, len(m.labels))
            left, right = np.broadcast_to(left, shape), np.broadcast_to(right, shape)
            above = np.where(np.isnan(left) | np.isnan(right), np.nan, left > right)
            if condition.op in ("gt", "lt"):
                return above
            previous = np.vstack([np.full((1, shape[1]), np.nan), above[:-1]])
            return above * (1 - previous)
        case Logic():
            values = [truth(m, arg) for arg in condition.args]
            combine = np.multiply if condition.op == "and" else np.maximum
            result = values[0]
            for value in values[1:]:
                result = combine(result, value)
            return result
        case Not():
            return 1 - truth(m, condition.arg)


def signal(m: Market, condition: Condition | None) -> np.ndarray:
    if condition is None:
        return np.zeros((m.n_days, len(m.labels)), dtype=bool)
    return truth(m, condition) == 1
