"""Frozen price snapshots. The only module that reads or writes price files."""

import hashlib
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from recon.data.manifest import (
    WINDOWS,
    Manifest,
    Window,
    WindowFractions,
    WindowName,
    read_manifest,
    snapshot_dir,
)

PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]
COLUMNS = ["date", "ticker", *PRICE_COLUMNS]


class SnapshotError(Exception):
    pass


def validate_prices(prices: pd.DataFrame) -> None:
    missing = set(COLUMNS) - set(prices.columns)
    if missing:
        raise SnapshotError(f"missing columns: {sorted(missing)}")
    values = prices[PRICE_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise SnapshotError("prices contain missing or non-finite values")
    if (prices[["open", "high", "low", "close"]] <= 0).to_numpy().any():
        raise SnapshotError("prices must be positive")
    if (prices["volume"] < 0).any():
        raise SnapshotError("volume must be non-negative")
    if (prices["high"] < prices["low"]).any():
        raise SnapshotError("high below low")
    if prices.duplicated(["date", "ticker"]).any():
        raise SnapshotError("duplicate (date, ticker) rows")
    if prices.groupby("ticker")["date"].count().nunique() != 1:
        raise SnapshotError("tickers do not share one trading calendar")


def _normalize(prices: pd.DataFrame) -> pd.DataFrame:
    df = prices[COLUMNS].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df["ticker"] = df["ticker"].astype(str)
    df[PRICE_COLUMNS] = df[PRICE_COLUMNS].astype("float64")
    return df.sort_values(["date", "ticker"]).reset_index(drop=True)


def content_hash(prices: pd.DataFrame) -> str:
    # CSV text keeps the hash stable across pandas/pyarrow versions
    text = prices.to_csv(index=False, float_format="%.10g", date_format="%Y-%m-%d")
    return hashlib.sha256(text.encode()).hexdigest()


def compute_windows(
    dates: pd.DatetimeIndex, fractions: WindowFractions
) -> dict[WindowName, Window]:
    n = len(dates)
    dev_end = int(n * fractions.dev)
    holdout_end = int(n * (fractions.dev + fractions.holdout))
    bounds = dict(
        zip(WINDOWS, [(0, dev_end), (dev_end, holdout_end), (holdout_end, n)], strict=True)
    )
    if any(hi - lo < 2 for lo, hi in bounds.values()):
        raise SnapshotError("not enough trading days for three windows")
    return {
        name: Window(start=dates[lo].date(), end=dates[hi - 1].date())
        for name, (lo, hi) in bounds.items()
    }


def freeze(
    prices: pd.DataFrame,
    *,
    name: str,
    universe: dict[str, list[str]],
    windows: WindowFractions,
    kind: Literal["real", "synthetic"],
    source: str,
    home: Path,
    world: dict[str, Any] | None = None,
) -> Manifest:
    """Validate, hash and write a snapshot. Identical data always maps to the same snapshot."""
    df = _normalize(prices)
    validate_prices(df)
    if set(df["ticker"]) != set(universe):
        raise SnapshotError("tickers in data do not match the universe")
    digest = content_hash(df)
    snapshot_id = f"{name}-{digest[:12]}"
    directory = snapshot_dir(home, snapshot_id)
    if (directory / "manifest.json").exists():
        return read_manifest(home, snapshot_id)

    dates = pd.DatetimeIndex(df["date"].unique())
    manifest = Manifest(
        id=snapshot_id,
        name=name,
        kind=kind,
        source=source,
        universe=universe,
        start=dates[0].date(),
        end=dates[-1].date(),
        n_days=len(dates),
        windows=compute_windows(dates, windows),
        content_sha256=digest,
        created_at=datetime.now(UTC),
        world=world,
    )
    directory.mkdir(parents=True, exist_ok=True)
    df.to_parquet(directory / "prices.parquet", index=False)
    tmp = directory / "manifest.json.tmp"
    tmp.write_text(manifest.model_dump_json(indent=2))
    os.replace(tmp, directory / "manifest.json")
    return manifest


def load_prices(home: Path, snapshot_id: str, window: WindowName | None = None) -> pd.DataFrame:
    """Load a snapshot after checking it is byte-for-byte what was frozen."""
    manifest = read_manifest(home, snapshot_id)
    df = pd.read_parquet(snapshot_dir(home, snapshot_id) / "prices.parquet")
    if content_hash(df) != manifest.content_sha256:
        raise SnapshotError(f"snapshot {snapshot_id} does not match its manifest hash")
    if window is None:
        return df
    w = manifest.windows[window]
    mask = (df["date"] >= pd.Timestamp(w.start)) & (df["date"] <= pd.Timestamp(w.end))
    return df[mask].reset_index(drop=True)
