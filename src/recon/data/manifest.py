from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from recon.config import Frozen

WindowName = Literal["dev", "holdout", "blind"]
WINDOWS: tuple[WindowName, ...] = ("dev", "holdout", "blind")


class WindowFractions(Frozen):
    dev: float = Field(0.70, gt=0)
    holdout: float = Field(0.18, gt=0)
    blind: float = Field(0.12, gt=0)

    @model_validator(mode="after")
    def _sum_to_one(self) -> "WindowFractions":
        if abs(self.dev + self.holdout + self.blind - 1) > 1e-9:
            raise ValueError("window fractions must sum to 1")
        return self


class SnapshotSpec(Frozen):
    name: str = Field(pattern=r"^[a-z0-9-]+$")
    start: date
    end: date
    universe: dict[str, list[str]] = Field(min_length=2)
    windows: WindowFractions = WindowFractions()
    min_coverage: float = Field(0.99, gt=0, le=1)


class Window(Frozen):
    start: date
    end: date


class Manifest(Frozen):
    id: str
    name: str
    kind: Literal["real", "synthetic"]
    source: str
    universe: dict[str, list[str]]
    start: date
    end: date
    n_days: int
    windows: dict[WindowName, Window]
    content_sha256: str
    created_at: datetime
    world: dict[str, Any] | None = None

    @property
    def tickers(self) -> list[str]:
        return sorted(self.universe)


def snapshot_dir(home: Path, snapshot_id: str) -> Path:
    return home / "snapshots" / snapshot_id


def read_manifest(home: Path, snapshot_id: str) -> Manifest:
    path = snapshot_dir(home, snapshot_id) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"unknown snapshot {snapshot_id!r} (no {path})")
    return Manifest.model_validate_json(path.read_text())


def list_manifests(home: Path) -> list[Manifest]:
    paths = sorted((home / "snapshots").glob("*/manifest.json"))
    return [Manifest.model_validate_json(p.read_text()) for p in paths]
