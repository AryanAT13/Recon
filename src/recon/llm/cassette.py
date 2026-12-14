"""Recorded model responses, so tests, reruns and debugging make no API calls."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Literal, cast, get_args

from recon.ledger import canonical_json
from recon.llm.providers import Request

Mode = Literal["live", "record", "replay", "auto"]


def resolve_mode(value: str = "") -> Mode:
    """The given mode, else $RECON_LLM_MODE, else auto."""
    mode = value or os.environ.get("RECON_LLM_MODE", "auto")
    if mode not in get_args(Mode):
        raise ValueError(f"LLM mode must be one of {get_args(Mode)}, not {mode!r}")
    return cast(Mode, mode)


class CassetteMiss(Exception):
    """Replay asked for a response that was never recorded; the inputs have changed."""


class Cassette:
    """live: never saved. record: call and save. replay: saved only. auto: saved, else call."""

    def __init__(self, directory: Path | None, mode: Mode) -> None:
        if mode != "live" and directory is None:
            raise ValueError(f"cassette mode {mode!r} needs a directory")
        self.directory, self.mode = directory, mode
        self._seen: Counter[str] = Counter()

    @staticmethod
    def key(provider: str, model: str, request: Request) -> str:
        fields = {"provider": provider, "model": model, **request.__dict__}
        if not request.options:
            del fields["options"]
        return hashlib.sha256(canonical_json(fields).encode()).hexdigest()[:24]

    def _path(self, key: str) -> Path:
        # repeated identical requests are numbered in the order this session sees them
        assert self.directory is not None
        return self.directory / f"{key}-{self._seen[key]}.json"

    def lookup(self, key: str) -> dict[str, Any] | None:
        if self.mode in ("live", "record"):
            return None
        path = self._path(key)
        if not path.exists():
            return None
        self._seen[key] += 1
        entry: dict[str, Any] = json.loads(path.read_text())
        return entry

    def store(self, key: str, entry: dict[str, Any]) -> None:
        if self.mode == "live":
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entry, indent=2))
        self._seen[key] += 1
