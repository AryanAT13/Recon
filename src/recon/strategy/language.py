"""The restricted strategy language. Strategies are data, never code."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Self

from pydantic import Discriminator, Field, Tag, model_validator

from recon.config import Family, Frozen

Unit = Literal["price", "return", "position", "volume", "vol", "atr"]


@dataclass(frozen=True)
class IndicatorSpec:
    unit: Unit
    window: tuple[int, int] | None


INDICATORS: dict[str, IndicatorSpec] = {
    "close": IndicatorSpec("price", None),
    "sma": IndicatorSpec("price", (2, 250)),
    "ema": IndicatorSpec("price", (2, 250)),
    "highest": IndicatorSpec("price", (2, 250)),
    "lowest": IndicatorSpec("price", (2, 250)),
    "momentum": IndicatorSpec("return", (1, 250)),
    "range_position": IndicatorSpec("position", (2, 250)),
    "volume_ratio": IndicatorSpec("volume", (2, 120)),
    "volatility": IndicatorSpec("vol", (5, 250)),
    "har_vol": IndicatorSpec("vol", None),
    "atr": IndicatorSpec("atr", (2, 100)),
    "ml_forecast": IndicatorSpec("return", (1, 20)),
}

IndicatorName = Literal[
    "close",
    "sma",
    "ema",
    "highest",
    "lowest",
    "momentum",
    "range_position",
    "volume_ratio",
    "volatility",
    "har_vol",
    "atr",
    "ml_forecast",
]
Constant = Annotated[float, Field(ge=-100, le=100, allow_inf_nan=False)]
MAX_COMPLEXITY = 14
MAX_DEPTH = 3


class Indicator(Frozen):
    ind: IndicatorName
    window: int | None = None

    @model_validator(mode="after")
    def _check_window(self) -> Self:
        bounds = INDICATORS[self.ind].window
        if bounds is None and self.window is not None:
            raise ValueError(f"{self.ind} takes no window")
        if bounds and (self.window is None or not bounds[0] <= self.window <= bounds[1]):
            raise ValueError(f"{self.ind} needs a window between {bounds[0]} and {bounds[1]}")
        return self

    @property
    def unit(self) -> Unit:
        return INDICATORS[self.ind].unit


def _operand_kind(value: Any) -> str:
    return "indicator" if isinstance(value, dict | Indicator) else "constant"


Operand = Annotated[
    Annotated[Indicator, Tag("indicator")] | Annotated[Constant, Tag("constant")],
    Discriminator(_operand_kind),
]


class Compare(Frozen):
    op: Literal["gt", "lt", "crosses_above", "crosses_below"]
    left: Operand
    right: Operand


class Logic(Frozen):
    op: Literal["and", "or"]
    args: list["Condition"] = Field(min_length=2, max_length=4)


class Not(Frozen):
    op: Literal["not"]
    arg: "Condition"


Condition = Annotated[Compare | Logic | Not, Field(discriminator="op")]
Logic.model_rebuild()
Not.model_rebuild()


class Strategy(Frozen):
    family: Family
    basket: Literal["all"] | list[str] = "all"
    entry: Condition
    exit: Condition | None = None
    stop_loss: float | None = Field(None, ge=0.01, le=0.5)
    atr_stop: float | None = Field(None, ge=0.5, le=6)
    max_holding_days: int | None = Field(None, ge=1, le=250)
    position_size: float = Field(1.0, ge=0.1, le=1.0)

    @model_validator(mode="after")
    def _has_exit_route(self) -> Self:
        if not (self.exit or self.stop_loss or self.atr_stop or self.max_holding_days):
            raise ValueError("needs an exit rule, a stop or a holding limit")
        if isinstance(self.basket, list) and not self.basket:
            raise ValueError("basket must name at least one asset")
        return self


ATR_STOP = Indicator(ind="atr", window=14)


def compares(condition: Condition) -> Iterator[Compare]:
    match condition:
        case Compare():
            yield condition
        case Logic():
            for arg in condition.args:
                yield from compares(arg)
        case Not():
            yield from compares(condition.arg)


def conditions(strategy: Strategy) -> list[Condition]:
    return [c for c in (strategy.entry, strategy.exit) if c is not None]


def indicators(strategy: Strategy) -> set[Indicator]:
    found = {
        side
        for condition in conditions(strategy)
        for compare in compares(condition)
        for side in (compare.left, compare.right)
        if isinstance(side, Indicator)
    }
    return found | {ATR_STOP} if strategy.atr_stop else found
