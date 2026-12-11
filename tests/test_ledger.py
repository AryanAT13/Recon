import sqlite3
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from recon.ledger import GENESIS, Ledger, LedgerCorrupted, LedgerError


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    return Ledger(tmp_path / "ledger.db")


def test_append_chains_hashes(ledger: Ledger) -> None:
    first = ledger.append("run-1", "run_started", {"seed": 7})
    second = ledger.append("run-1", "tool_call", {"tool": "ping"})
    assert (first.seq, first.prev_hash) == (1, GENESIS)
    assert (second.seq, second.prev_hash) == (2, first.hash)
    assert ledger.verify() == 2
    assert ledger.head() == second.hash


def test_events_filter_by_run_and_kind(ledger: Ledger) -> None:
    ledger.append("a", "x", {})
    ledger.append("b", "x", {})
    ledger.append("a", "y", {})
    assert [e.seq for e in ledger.events(run_id="a")] == [1, 3]
    assert [e.seq for e in ledger.events(kind="x")] == [1, 2]
    assert [e.payload for e in ledger.events(run_id="a", kind="y")] == [{}]


def test_update_and_delete_are_rejected(ledger: Ledger, tmp_path: Path) -> None:
    ledger.append("run-1", "verdict", {"passed": False})
    db = sqlite3.connect(tmp_path / "ledger.db")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db.execute("UPDATE events SET payload = '{\"passed\":true}'")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db.execute("DELETE FROM events")


def test_verify_detects_tampering_around_triggers(ledger: Ledger, tmp_path: Path) -> None:
    for i in range(5):
        ledger.append("run-1", "strategy", {"i": i})
    db = sqlite3.connect(tmp_path / "ledger.db")
    db.execute("DROP TRIGGER events_no_update")
    db.execute("UPDATE events SET payload = '{\"i\":99}' WHERE seq = 3")
    db.commit()
    with pytest.raises(LedgerCorrupted) as err:
        ledger.verify()
    assert err.value.seq == 3


def test_verify_detects_deleted_event(ledger: Ledger, tmp_path: Path) -> None:
    for i in range(3):
        ledger.append("run-1", "strategy", {"i": i})
    db = sqlite3.connect(tmp_path / "ledger.db")
    db.execute("DROP TRIGGER events_no_delete")
    db.execute("DELETE FROM events WHERE seq = 2")
    db.commit()
    with pytest.raises(LedgerCorrupted):
        ledger.verify()


def test_keyed_append_is_idempotent(ledger: Ledger) -> None:
    first = ledger.append("run-1", "backtest", {"sharpe": 0.4}, key="run-1/c1/r1/backtest")
    again = ledger.append("run-1", "backtest", {"sharpe": 0.4}, key="run-1/c1/r1/backtest")
    assert again == first
    assert ledger.verify() == 1
    with pytest.raises(LedgerError, match="different content"):
        ledger.append("run-1", "backtest", {"sharpe": 0.9}, key="run-1/c1/r1/backtest")


def test_readonly_ledger_cannot_write(ledger: Ledger, tmp_path: Path) -> None:
    ledger.append("run-1", "x", {})
    with Ledger(tmp_path / "ledger.db", readonly=True) as reader:
        assert reader.verify() == 1
        with pytest.raises(sqlite3.OperationalError):
            reader.append("run-1", "y", {})


def test_nan_payloads_are_rejected(ledger: Ledger) -> None:
    with pytest.raises(ValueError):
        ledger.append("run-1", "x", {"value": float("nan")})
    assert ledger.verify() == 0


def test_hashes_do_not_depend_on_wall_clock(tmp_path: Path) -> None:
    heads = []
    for name in ("a.db", "b.db"):
        with Ledger(tmp_path / name) as ledger:
            ledger.append("run-1", "x", {"v": 1})
            ledger.append("run-1", "y", {"v": [1, 2]})
            heads.append(ledger.head())
    assert heads[0] == heads[1]


payloads = st.dictionaries(st.text(max_size=5), st.integers() | st.text(max_size=10), max_size=4)


@settings(max_examples=25, deadline=None)
@given(events=st.lists(payloads, min_size=1, max_size=15), data=st.data())
def test_any_single_edit_breaks_the_chain(tmp_path_factory, events, data) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path_factory.mktemp("ledger") / "ledger.db"
    with Ledger(path) as ledger:
        for payload in events:
            ledger.append("run", "event", payload)
        assert ledger.verify() == len(events)
        target = data.draw(st.integers(1, len(events)))
        db = sqlite3.connect(path)
        db.execute("DROP TRIGGER events_no_update")
        db.execute("UPDATE events SET kind = 'forged' WHERE seq = ?", (target,))
        db.commit()
        db.close()
        with pytest.raises(LedgerCorrupted):
            ledger.verify()
