import hashlib
import os
from pathlib import Path
from typing import Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field

Family = Literal[
    "trend",
    "mean_reversion",
    "breakout",
    "volatility_regime",
    "volume_confirmation",
    "combination",
]
FAMILIES: tuple[Family, ...] = get_args(Family)


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Brief(Frozen):
    themes: list[str] = []
    allowed_families: list[Family] = Field(default=list(FAMILIES), min_length=1)
    preferences: list[str] = []


class Budgets(Frozen):
    max_strategies: int = Field(60, ge=1)
    max_cycles: int = Field(12, ge=1)
    max_rounds: int = Field(3, ge=1, le=10)
    max_model_calls_per_cycle: int = Field(40, ge=1)
    max_cost_per_cycle_usd: float = Field(0.50, gt=0)
    promote_target: int = Field(3, ge=1)


class ModelProfile(Frozen):
    provider: Literal["gemini"] = "gemini"
    model: str
    temperature: float = Field(0.7, ge=0, le=2)


class RunSpec(Frozen):
    snapshot: str
    seed: int
    autonomy: Literal["supervised", "benchmark"] = "supervised"
    brief: Brief = Brief()
    budgets: Budgets = Budgets()
    model: ModelProfile


def load_run_spec(path: Path) -> RunSpec:
    return RunSpec.model_validate(yaml.safe_load(path.read_text()))


def derive_seed(seed: int, *names: str) -> int:
    digest = hashlib.sha256(":".join([str(seed), *names]).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def recon_home() -> Path:
    return Path(os.environ.get("RECON_HOME", "var")).resolve()
