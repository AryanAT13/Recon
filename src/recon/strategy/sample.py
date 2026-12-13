"""Random valid strategies: the agent-free baseline and a source of property-test cases."""

import random
from collections.abc import Sequence

from recon.config import FAMILIES
from recon.strategy.compiler import Compiled, CompileFailed, compile_strategy
from recon.strategy.language import INDICATORS, Compare, Condition, Indicator, Logic, Strategy

WINDOWS = (3, 5, 10, 20, 50, 100, 200)
THRESHOLDS = {
    "return": (-0.1, 0.1),
    "position": (0.05, 0.95),
    "volume": (0.5, 2.5),
    "vol": (0.1, 0.6),
    "atr": (0.005, 0.05),
}


# the original menu; random search adds the learned signal only when asked to
CLASSIC = tuple(n for n in INDICATORS if n != "ml_forecast")


def _indicator(rng: random.Random, menu: Sequence[str], unit: str | None = None) -> Indicator:
    names = [n for n in menu if unit is None or INDICATORS[n].unit == unit]
    name = rng.choice(names)
    bounds = INDICATORS[name].window
    window = rng.choice([w for w in WINDOWS if bounds[0] <= w <= bounds[1]]) if bounds else None
    return Indicator.model_validate({"ind": name, "window": window})


def _compare(rng: random.Random, menu: Sequence[str]) -> Compare:
    left = _indicator(rng, menu)
    if left.unit == "price" or rng.random() < 0.3:
        right: Indicator | float = _indicator(rng, menu, left.unit)
    else:
        right = round(rng.uniform(*THRESHOLDS[left.unit]), 3)
    op = rng.choice(["gt", "lt", "crosses_above", "crosses_below"])
    return Compare.model_validate({"op": op, "left": left, "right": right})


def _condition(rng: random.Random, menu: Sequence[str]) -> Condition:
    if rng.random() < 0.3:
        op = rng.choice(["and", "or"])
        args = [_compare(rng, menu), _compare(rng, menu)]
        return Logic.model_validate({"op": op, "args": args})
    return _compare(rng, menu)


def sample_strategy(
    rng: random.Random, labels: Sequence[str], menu: Sequence[str] = CLASSIC
) -> Compiled:
    """Draw strategies until one compiles; most do on the first try."""
    while True:
        strategy = Strategy(
            family=rng.choice(FAMILIES),
            entry=_condition(rng, menu),
            exit=_condition(rng, menu) if rng.random() < 0.7 else None,
            stop_loss=round(rng.uniform(0.03, 0.2), 2) if rng.random() < 0.3 else None,
            max_holding_days=rng.choice([5, 10, 20, 60, 120]),
        )
        try:
            return compile_strategy(strategy, labels)
        except CompileFailed:
            continue
