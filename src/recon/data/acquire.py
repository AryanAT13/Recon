from datetime import timedelta

import pandas as pd

from recon.data.manifest import SnapshotSpec
from recon.data.snapshot import PRICE_COLUMNS, SnapshotError


def download(spec: SnapshotSpec) -> pd.DataFrame:
    """Fetch split- and dividend-adjusted daily bars from Yahoo Finance."""
    import yfinance as yf

    tickers = sorted(spec.universe)
    raw = yf.download(
        tickers,
        start=spec.start.isoformat(),
        end=(spec.end + timedelta(days=1)).isoformat(),
        auto_adjust=True,
        actions=False,
        progress=False,
        threads=True,
    )
    if raw is None or raw.empty:
        raise SnapshotError("yfinance returned no data")
    long = raw.stack(level="Ticker", future_stack=True).reset_index()
    long.columns = [str(c).lower() for c in long.columns]
    return align(long, tickers, spec.min_coverage)


def align(prices: pd.DataFrame, tickers: list[str], min_coverage: float) -> pd.DataFrame:
    """Keep only dates every ticker traded, after checking each ticker covers enough of history."""
    df = prices.dropna(subset=PRICE_COLUMNS)
    total_days = prices["date"].nunique()
    counts = df.groupby("ticker")["date"].nunique().reindex(tickers, fill_value=0)
    thin = counts[counts < min_coverage * total_days]
    if not thin.empty:
        raise SnapshotError(f"insufficient history for: {', '.join(thin.index)}")

    per_date = df.groupby("date")["ticker"].nunique()
    common = per_date[per_date == len(tickers)].index
    df = df[df["date"].isin(common)].copy()
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    return df.reset_index(drop=True)
