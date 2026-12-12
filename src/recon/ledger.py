import hashlib
import json
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

GENESIS = "0" * 64

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    key TEXT UNIQUE,
    payload TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS events_run_kind ON events (run_id, kind);
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
"""

_COLUMNS = "seq, run_id, kind, key, payload, recorded_at, prev_hash, hash"


class LedgerError(Exception):
    pass


class LedgerCorrupted(LedgerError):
    def __init__(self, seq: int, reason: str) -> None:
        super().__init__(f"ledger corrupted at seq {seq}: {reason}")
        self.seq = seq


@dataclass(frozen=True)
class Event:
    seq: int
    run_id: str
    kind: str
    key: str | None
    payload: dict[str, Any]
    recorded_at: str
    prev_hash: str
    hash: str


def canonical_json(obj: Any) -> str:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _digest(prev_hash: str, seq: int, run_id: str, kind: str, key: str | None, payload: str) -> str:
    # recorded_at is deliberately excluded so replays reproduce identical hashes
    body = canonical_json([prev_hash, seq, run_id, kind, key, payload])
    return hashlib.sha256(body.encode()).hexdigest()


def _event(row: tuple[Any, ...]) -> Event:
    seq, run_id, kind, key, payload, recorded_at, prev_hash, hash_ = row
    return Event(seq, run_id, kind, key, json.loads(payload), recorded_at, prev_hash, hash_)


class Ledger:
    """Append-only, hash-chained event log. Rows can be added, never changed or removed."""

    def __init__(self, path: Path, readonly: bool = False) -> None:
        if readonly:
            self._db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(path, isolation_level=None)
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(_SCHEMA)

    def append(
        self, run_id: str, kind: str, payload: dict[str, Any], key: str | None = None
    ) -> Event:
        """Append an event. Re-appending an existing key returns the original event."""
        payload_json = canonical_json(payload)
        self._db.execute("BEGIN IMMEDIATE")
        try:
            if key is not None:
                row = self._db.execute(
                    f"SELECT {_COLUMNS} FROM events WHERE key = ?", (key,)
                ).fetchone()
                if row is not None:
                    existing = _event(row)
                    if (existing.run_id, existing.kind, row[4]) != (run_id, kind, payload_json):
                        raise LedgerError(f"key {key!r} already recorded with different content")
                    self._db.execute("COMMIT")
                    return existing
            last = self._db.execute(
                "SELECT seq, hash FROM events ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            seq, prev_hash = (last[0] + 1, last[1]) if last else (1, GENESIS)
            hash_ = _digest(prev_hash, seq, run_id, kind, key, payload_json)
            recorded_at = datetime.now(UTC).isoformat()
            self._db.execute(
                f"INSERT INTO events ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (seq, run_id, kind, key, payload_json, recorded_at, prev_hash, hash_),
            )
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        return Event(seq, run_id, kind, key, payload, recorded_at, prev_hash, hash_)

    def events(self, run_id: str | None = None, kind: str | None = None) -> Iterator[Event]:
        sql = f"SELECT {_COLUMNS} FROM events WHERE (?1 IS NULL OR run_id = ?1)"
        sql += " AND (?2 IS NULL OR kind = ?2) ORDER BY seq"
        for row in self._db.execute(sql, (run_id, kind)):
            yield _event(row)

    def event(self, seq: int) -> Event:
        row = self._db.execute(f"SELECT {_COLUMNS} FROM events WHERE seq = ?", (seq,)).fetchone()
        if row is None:
            raise LedgerError(f"no event {seq}")
        return _event(row)

    def find(self, key: str) -> Event | None:
        row = self._db.execute(f"SELECT {_COLUMNS} FROM events WHERE key = ?", (key,)).fetchone()
        return None if row is None else _event(row)

    def verify(self) -> int:
        """Recompute the hash chain. Returns the event count or raises LedgerCorrupted."""
        prev_hash, count = GENESIS, 0
        for row in self._db.execute(f"SELECT {_COLUMNS} FROM events ORDER BY seq"):
            seq, run_id, kind, key, payload, _, stored_prev, stored_hash = row
            count += 1
            if seq != count:
                raise LedgerCorrupted(seq, f"expected seq {count}")
            if stored_prev != prev_hash:
                raise LedgerCorrupted(seq, "broken link to previous event")
            if _digest(prev_hash, seq, run_id, kind, key, payload) != stored_hash:
                raise LedgerCorrupted(seq, "content does not match its hash")
            prev_hash = stored_hash
        return count

    def head(self) -> str:
        row = self._db.execute("SELECT hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        return row[0] if row else GENESIS

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
