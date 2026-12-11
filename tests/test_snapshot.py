from pathlib import Path

import pandas as pd
import pytest
from conftest import UNIVERSE, make_prices

from recon.data.acquire import align
from recon.data.manifest import Manifest, SnapshotSpec, WindowFractions, list_manifests
from recon.data.snapshot import SnapshotError, freeze, load_prices, snapshot_dir


def _freeze(prices: pd.DataFrame, home: Path) -> Manifest:
    return freeze(
        prices,
        name="test",
        universe=UNIVERSE,
        windows=WindowFractions(),
        kind="synthetic",
        source="test",
        home=home,
    )


def test_freezing_same_data_twice_gives_same_snapshot(home: Path) -> None:
    first = _freeze(make_prices(), home)
    shuffled = make_prices().sample(frac=1, random_state=1)
    assert _freeze(shuffled, home).id == first.id
    assert len(list_manifests(home)) == 1


def test_different_data_gives_different_snapshot(home: Path) -> None:
    assert _freeze(make_prices(seed=0), home).id != _freeze(make_prices(seed=1), home).id


def test_windows_are_chronological_and_cover_history(snapshot: Manifest, home: Path) -> None:
    w = snapshot.windows
    assert snapshot.start == w["dev"].start
    assert w["dev"].end < w["holdout"].start
    assert w["holdout"].end < w["blind"].start
    assert w["blind"].end == snapshot.end
    days = {name: load_prices(home, snapshot.id, name)["date"].nunique() for name in w}
    assert sum(days.values()) == snapshot.n_days
    assert days["dev"] == int(snapshot.n_days * 0.70)


def test_load_detects_modified_prices(snapshot: Manifest, home: Path) -> None:
    path = snapshot_dir(home, snapshot.id) / "prices.parquet"
    df = pd.read_parquet(path)
    df.loc[10, "close"] *= 1.01
    df.to_parquet(path, index=False)
    with pytest.raises(SnapshotError, match="does not match"):
        load_prices(home, snapshot.id)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("close", float("nan"), "non-finite"),
        ("close", -1.0, "positive"),
        ("volume", -5.0, "non-negative"),
        ("high", 0.001, "high below low"),
    ],
)
def test_freeze_rejects_bad_rows(home: Path, column: str, value: float, message: str) -> None:
    prices = make_prices()
    prices.loc[3, column] = value
    with pytest.raises(SnapshotError, match=message):
        _freeze(prices, home)


def test_freeze_rejects_ragged_calendar(home: Path) -> None:
    prices = make_prices().drop(index=5)
    with pytest.raises(SnapshotError, match="calendar"):
        _freeze(prices, home)


def test_align_drops_partial_dates_and_repairs_bars() -> None:
    prices = make_prices(n_days=200)
    prices = prices.drop(prices[(prices.ticker == "KO")].index[:1])
    prices.loc[prices.index[50], "high"] = prices.loc[prices.index[50], "close"] * 0.9
    aligned = align(prices, list(UNIVERSE), min_coverage=0.99)
    assert aligned["date"].nunique() == 199
    assert (aligned["high"] >= aligned[["open", "close"]].max(axis=1)).all()


def test_align_rejects_thin_ticker() -> None:
    prices = make_prices(n_days=200)
    prices = prices.drop(prices[prices.ticker == "KO"].index[:20])
    with pytest.raises(SnapshotError, match="KO"):
        align(prices, list(UNIVERSE), min_coverage=0.99)


def test_window_fractions_must_sum_to_one() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        WindowFractions(dev=0.7, holdout=0.2, blind=0.2)


def test_repo_data_config_is_valid() -> None:
    import yaml

    spec = SnapshotSpec.model_validate(yaml.safe_load(Path("configs/data.yaml").read_text()))
    assert len(spec.universe) == 50


@pytest.mark.network
def test_download_real_bars() -> None:
    from datetime import date

    from recon.data.acquire import download

    spec = SnapshotSpec(
        name="probe",
        start=date(2024, 1, 2),
        end=date(2024, 2, 29),
        universe={"AAPL": ["Apple"], "MSFT": ["Microsoft"]},
    )
    prices = download(spec)
    assert set(prices["ticker"]) == {"AAPL", "MSFT"}
    assert prices["date"].nunique() > 30
