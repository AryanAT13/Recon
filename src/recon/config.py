import hashlib
import os
from pathlib import Path
from typing import Any, Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Family = Literal[
    "trend",
    "mean_reversion",
    "breakout",
    "volatility_regime",
    "volume_confirmation",
    "combination",
]
FAMILIES: tuple[Family, ...] = get_args(Family)
# how many past cycles' lessons the Quant is shown
MAX_LESSONS = 8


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


ProviderName = Literal["gemini", "cloudflare"]


class ModelProfile(Frozen):
    provider: ProviderName
    model: str
    temperature: float = Field(0.7, ge=0, le=2)
    max_output_tokens: int = Field(4096, ge=64)
    usd_per_m_input: float = Field(0.0, ge=0)
    usd_per_m_output: float = Field(0.0, ge=0)
    # extra request fields for OpenAI-compatible providers, e.g. switching off a model's thinking
    options: dict[str, Any] = {}


class RetryPolicy(Frozen):
    max_attempts: int = Field(5, ge=1)
    base_delay_s: float = Field(2.0, ge=0)
    max_delay_s: float = Field(60.0, ge=0)
    timeout_s: float = Field(90.0, gt=0)


class ModelConfig(Frozen):
    profiles: dict[str, ModelProfile]
    primary: str
    backup: str | None = None
    min_interval_s: dict[ProviderName, float] = {"gemini": 4.5, "cloudflare": 1.0}
    retry: RetryPolicy = RetryPolicy()
    max_repairs: int = Field(2, ge=0, le=5)

    @model_validator(mode="after")
    def _known_profiles(self) -> "ModelConfig":
        for name in (self.primary, self.backup):
            if name is not None and name not in self.profiles:
                raise ValueError(f"unknown model profile {name!r}")
        return self


def load_model_config(path: Path) -> ModelConfig:
    """YAML profiles; RECON_PRIMARY_PROFILE / RECON_BACKUP_PROFILE ("none") override the choice."""
    raw = yaml.safe_load(path.read_text())
    if primary := os.environ.get("RECON_PRIMARY_PROFILE"):
        raw["primary"] = primary
    if backup := os.environ.get("RECON_BACKUP_PROFILE"):
        raw["backup"] = None if backup == "none" else backup
    return ModelConfig.model_validate(raw)


class RunSpec(Frozen):
    snapshot: str
    seed: int
    autonomy: Literal["supervised", "benchmark"] = "supervised"
    # debate ablation: model and automatic objections, automatic only, or no risk review at all
    risk_review: Literal["model", "auto", "off"] = "model"
    brief: Brief = Brief()
    budgets: Budgets = Budgets()
    models: Path = Path("configs/models.yaml")


def load_run_spec(path: Path) -> RunSpec:
    return RunSpec.model_validate(yaml.safe_load(path.read_text()))


def derive_seed(seed: int, *names: str) -> int:
    digest = hashlib.sha256(":".join([str(seed), *names]).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def recon_home() -> Path:
    return Path(os.environ.get("RECON_HOME", "var")).resolve()
