import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from recon.ledger import canonical_json
from recon.strategy.language import (
    MAX_COMPLEXITY,
    MAX_DEPTH,
    Compare,
    Condition,
    Indicator,
    Logic,
    Not,
    Operand,
    Strategy,
    compares,
    conditions,
)


class CompileFailed(Exception):
    def __init__(self, errors: list[dict[str, str]]) -> None:
        super().__init__("; ".join(f"{e['loc']}: {e['message']}" for e in errors))
        self.errors = errors


@dataclass(frozen=True)
class Compiled:
    strategy: Strategy
    fingerprint: str
    skeleton: str
    complexity: int
    description: str


def trial_key(compiled: Compiled, seed: int) -> str:
    """Identity across runs; asset labels mean different assets under different seeds."""
    if compiled.strategy.basket == "all":
        return compiled.fingerprint
    return f"s{seed}-{compiled.fingerprint}"


def compile_strategy(raw: dict[str, Any] | Strategy, labels: Sequence[str]) -> Compiled:
    """Validate a strategy and return its canonical form, identity and plain-language rules."""
    try:
        strategy = raw if isinstance(raw, Strategy) else Strategy.model_validate(raw)
    except ValidationError as exc:
        errors = [
            {"loc": ".".join(str(p) for p in err["loc"]) or "strategy", "message": err["msg"]}
            for err in exc.errors()
        ]
        raise CompileFailed(errors) from exc

    errors = _semantic_errors(strategy, labels)
    if errors:
        raise CompileFailed(errors)
    canonical = canonicalize(strategy, labels)
    return Compiled(
        strategy=canonical,
        fingerprint=_hash(_identity(canonical)),
        skeleton=_hash(_coarsen(_identity(canonical))),
        complexity=complexity(canonical),
        description=describe(strategy),
    )


def complexity(strategy: Strategy) -> int:
    def nodes(c: Condition) -> int:
        match c:
            case Compare():
                return 1 + sum(isinstance(side, Indicator) for side in (c.left, c.right))
            case Logic():
                return 1 + sum(nodes(a) for a in c.args)
            case Not():
                return 1 + nodes(c.arg)

    extras = [strategy.stop_loss, strategy.atr_stop, strategy.max_holding_days]
    return sum(nodes(c) for c in conditions(strategy)) + sum(e is not None for e in extras)


def _depth(c: Condition) -> int:
    match c:
        case Compare():
            return 1
        case Logic():
            return 1 + max(_depth(a) for a in c.args)
        case Not():
            return 1 + _depth(c.arg)


def _semantic_errors(strategy: Strategy, labels: Sequence[str]) -> list[dict[str, str]]:
    errors = []
    if isinstance(strategy.basket, list):
        unknown = sorted(set(strategy.basket) - set(labels))
        if unknown:
            errors.append({"loc": "basket", "message": f"unknown assets: {unknown}"})
        if len(set(strategy.basket)) != len(strategy.basket):
            errors.append({"loc": "basket", "message": "duplicate assets"})
    for side, condition in (("entry", strategy.entry), ("exit", strategy.exit)):
        if condition is None:
            continue
        if _depth(condition) > MAX_DEPTH:
            errors.append({"loc": side, "message": f"nesting deeper than {MAX_DEPTH}"})
        errors += [{"loc": side, "message": m} for c in compares(condition) if (m := _check(c))]
    if (score := complexity(strategy)) > MAX_COMPLEXITY:
        errors.append({"loc": "strategy", "message": f"complexity {score} > {MAX_COMPLEXITY}"})
    return errors


def _check(c: Compare) -> str | None:
    sides = [s for s in (c.left, c.right) if isinstance(s, Indicator)]
    if not sides:
        return "compares two constants"
    if len(sides) == 2:
        a, b = sides
        if a == b:
            return f"compares {a.ind} with itself"
        if a.unit != b.unit:
            return f"{a.ind} ({a.unit}) is not comparable with {b.ind} ({b.unit})"
        return None
    if sides[0].unit == "price":
        return f"{sides[0].ind} is a price level; compare it only with other price indicators"
    return None


def canonicalize(strategy: Strategy, labels: Sequence[str]) -> Strategy:
    basket = strategy.basket
    if isinstance(basket, list):
        unique = sorted(set(basket))
        basket = "all" if unique == sorted(labels) else unique
    exit_ = _canon(strategy.exit) if strategy.exit else None
    return strategy.model_copy(
        update={"basket": basket, "entry": _canon(strategy.entry), "exit": exit_}
    )


def _canon(c: Condition) -> Condition:
    match c:
        case Compare(op="lt"):
            return Compare(op="gt", left=c.right, right=c.left)
        case Compare(op="crosses_below"):
            return Compare(op="crosses_above", left=c.right, right=c.left)
        case Compare():
            return c
        case Not(arg=Not() as inner):
            return _canon(inner.arg)
        case Not():
            return Not(op="not", arg=_canon(c.arg))
        case Logic():
            flat: dict[str, Condition] = {}
            for arg in c.args:
                arg = _canon(arg)
                for item in arg.args if isinstance(arg, Logic) and arg.op == c.op else [arg]:
                    flat[canonical_json(item.model_dump(mode="json"))] = item
            args = [flat[key] for key in sorted(flat)]
            return args[0] if len(args) == 1 else Logic(op=c.op, args=args)


def _identity(strategy: Strategy) -> dict[str, Any]:
    return strategy.model_dump(mode="json", exclude={"family"})


def _coarsen(value: Any, key: str = "") -> Any:
    """Bucket numbers so that small parameter tweaks share a skeleton."""
    if isinstance(value, dict):
        return {k: _coarsen(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_coarsen(v) for v in value]
    if isinstance(value, bool) or not isinstance(value, int | float) or value == 0:
        return value
    if key in ("window", "max_holding_days"):
        return round(2 * math.log2(value))
    return float(f"{value:.1g}")


def _hash(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()[:16]


_PHRASES = {
    "close": "the close",
    "sma": "the {w}-day simple moving average",
    "ema": "the {w}-day exponential moving average",
    "highest": "the prior {w}-day high",
    "lowest": "the prior {w}-day low",
    "momentum": "{w}-day momentum",
    "range_position": "the position within the {w}-day range",
    "volume_ratio": "volume relative to its {w}-day average",
    "volatility": "{w}-day volatility",
    "har_vol": "the HAR volatility forecast",
    "atr": "the {w}-day average true range",
    "ml_forecast": "the learned {w}-day return forecast",
}


def _operand(o: Operand) -> str:
    return _PHRASES[o.ind].format(w=o.window) if isinstance(o, Indicator) else f"{o:g}"


def _condition(c: Condition) -> str:
    match c:
        case Compare():
            verb = {"gt": "is above", "lt": "is below"}.get(c.op, c.op.replace("_", " "))
            return f"{_operand(c.left)} {verb} {_operand(c.right)}"
        case Logic():
            return f" {c.op} ".join(
                f"({_condition(a)})" if isinstance(a, Logic) else _condition(a) for a in c.args
            )
        case Not():
            return f"it is not the case that {_condition(c.arg)}"


def describe(s: Strategy) -> str:
    parts = [f"Enter when {_condition(s.entry)}."]
    if s.exit:
        parts.append(f"Exit when {_condition(s.exit)}.")
    if s.stop_loss:
        parts.append(f"Stop out {s.stop_loss:.0%} below the entry price.")
    if s.atr_stop:
        parts.append(f"Stop out {s.atr_stop:g} average true ranges below the entry price.")
    if s.max_holding_days:
        parts.append(f"Exit after at most {s.max_holding_days} days.")
    basket = "every asset" if s.basket == "all" else ", ".join(s.basket)
    parts.append(f"Trades {basket}, equally weighted, at {s.position_size:.0%} of each slot.")
    return " ".join(parts)
