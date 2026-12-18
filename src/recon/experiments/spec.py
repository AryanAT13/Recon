"""Declarative experiments: worlds x arms, every run in its own home so none can sway another."""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field

from recon.config import Frozen


class World(Frozen):
    beta: float = Field(ge=0, le=1)
    seed: int
    lookback: int = 5

    @property
    def tag(self) -> str:
        return f"b{round(self.beta * 100):03d}-s{self.seed}"

    @property
    def kind(self) -> str:
        return "null" if self.beta == 0 else f"planted β={self.beta:g}"


class Arm(Frozen):
    kind: Literal["research", "baseline"] = "research"
    risk_review: Literal["model", "auto", "off"] = "model"
    max_rounds: int | None = Field(None, ge=1, le=10)
    # a comparison arm runs on one model profile with no backup, so results are attributable
    primary: str | None = None
    strategies: int = Field(60, ge=1)
    ml: bool = False


class ExperimentSpec(Frozen):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,40}$")
    description: str
    base: str
    template: Path
    worlds: list[World] = Field(min_length=1)
    arms: dict[str, Arm] = Field(min_length=1)
    replay_check: bool = False

    def runs(self) -> list[tuple[str, Arm, World]]:
        return [(name, arm, w) for name, arm in self.arms.items() for w in self.worlds]

    def home(self, root: Path, arm: str, world: World) -> Path:
        return root / "experiments" / self.name / arm / world.tag

    def template_spec(self) -> dict[str, Any]:
        raw: dict[str, Any] = yaml.safe_load(self.template.read_text())
        return raw


def run_id(arm: str, world: World) -> str:
    return f"{arm}-{world.tag}"


def load_experiment(path: Path) -> ExperimentSpec:
    return ExperimentSpec.model_validate(yaml.safe_load(path.read_text()))
