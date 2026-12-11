import json
import random
from pathlib import Path
from typing import Any, get_args

import pytest

from recon.strategy.compiler import CompileFailed, compile_strategy
from recon.strategy.language import INDICATORS, IndicatorName
from recon.strategy.sample import sample_strategy

LABELS = ["A01", "A02", "A03"]
EXAMPLES = sorted(p for p in Path("configs/strategies").glob("*.json") if "invalid" not in p.name)


def ind(name: str, window: int | None = None) -> dict[str, Any]:
    return {"ind": name} if window is None else {"ind": name, "window": window}


def cmp(op: str, left: Any, right: Any) -> dict[str, Any]:
    return {"op": op, "left": left, "right": right}


def strategy(**overrides: Any) -> dict[str, Any]:
    base = {
        "family": "trend",
        "entry": cmp("gt", ind("sma", 20), ind("sma", 100)),
        "max_holding_days": 20,
    }
    return base | overrides


def errors_of(raw: dict[str, Any]) -> str:
    with pytest.raises(CompileFailed) as exc:
        compile_strategy(raw, LABELS)
    return str(exc.value)


def test_indicator_literal_matches_specs() -> None:
    assert get_args(IndicatorName) == tuple(INDICATORS)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_example_strategies_compile(path: Path) -> None:
    compiled = compile_strategy(json.loads(path.read_text()), LABELS)
    assert len(compiled.fingerprint) == 16


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (strategy(entry=cmp("gt", ind("sma", 300), ind("sma", 10))), "between 2 and 250"),
        (strategy(entry=cmp("gt", ind("har_vol", 5), 0.2)), "takes no window"),
        (strategy(entry=cmp("gt", ind("sma", 20), 50)), "price level"),
        (strategy(entry=cmp("gt", ind("momentum", 5), ind("volatility", 20))), "not comparable"),
        (strategy(entry=cmp("gt", 1, 0)), "two constants"),
        (strategy(entry=cmp("gt", ind("sma", 20), ind("sma", 20))), "with itself"),
        (strategy(basket=["A01", "A99"]), "unknown assets"),
        (strategy(basket=["A01", "A01"]), "duplicate assets"),
        (strategy(max_holding_days=None), "needs an exit rule"),
        (strategy(entry=cmp("gt", ind("momentum", 5), 1000)), "less than or equal to 100"),
        (strategy(leverage=3), "Extra inputs are not permitted"),
        (
            strategy(
                entry={
                    "op": "not",
                    "arg": {
                        "op": "not",
                        "arg": {"op": "not", "arg": cmp("gt", ind("momentum", 5), 0)},
                    },
                }
            ),
            "nesting deeper",
        ),
        (
            strategy(
                entry={
                    "op": "and",
                    "args": [cmp("gt", ind("sma", w), ind("ema", w)) for w in (5, 10, 20, 50)],
                },
                exit=cmp("gt", ind("sma", 5), ind("sma", 50)),
            ),
            "complexity",
        ),
    ],
)
def test_invalid_strategies_are_rejected(raw: dict[str, Any], message: str) -> None:
    assert message in errors_of(raw)


def test_errors_are_machine_readable() -> None:
    with pytest.raises(CompileFailed) as exc:
        compile_strategy(strategy(entry=cmp("gt", ind("momentum", 0), 0)), LABELS)
    assert exc.value.errors == [
        {
            "loc": "entry.gt.left.indicator",
            "message": "Value error, momentum needs a window between 1 and 250",
        }
    ]


def test_equivalent_forms_share_a_fingerprint() -> None:
    fast_over_slow = cmp("gt", ind("sma", 20), ind("sma", 100))
    volume = cmp("gt", ind("volume_ratio", 20), 1.5)
    variants = [
        strategy(entry={"op": "and", "args": [fast_over_slow, volume]}),
        strategy(entry={"op": "and", "args": [volume, cmp("lt", ind("sma", 100), ind("sma", 20))]}),
        strategy(
            entry={"op": "and", "args": [volume, {"op": "and", "args": [fast_over_slow, volume]}]}
        ),
        strategy(
            entry={"op": "and", "args": [fast_over_slow, volume]},
            family="combination",
            basket=LABELS,
        ),
    ]
    assert len({compile_strategy(v, LABELS).fingerprint for v in variants}) == 1


def test_double_negation_cancels() -> None:
    volume = cmp("gt", ind("volume_ratio", 20), 1.5)
    twice = strategy(entry={"op": "not", "arg": {"op": "not", "arg": volume}})
    assert (
        compile_strategy(twice, LABELS).fingerprint
        == compile_strategy(strategy(entry=volume), LABELS).fingerprint
    )


def test_parameter_changes_alter_identity_but_tweaks_share_a_skeleton() -> None:
    base = compile_strategy(strategy(), LABELS)
    tweak = compile_strategy(strategy(entry=cmp("gt", ind("sma", 22), ind("sma", 100))), LABELS)
    different = compile_strategy(strategy(entry=cmp("gt", ind("sma", 50), ind("sma", 100))), LABELS)
    assert base.fingerprint != tweak.fingerprint
    assert base.skeleton == tweak.skeleton
    assert base.skeleton != different.skeleton


def test_description_is_plain_language() -> None:
    raw = strategy(
        entry=cmp("crosses_above", ind("sma", 20), ind("sma", 100)),
        exit=cmp("lt", ind("close"), ind("lowest", 20)),
        stop_loss=0.08,
        basket=["A02"],
    )
    assert compile_strategy(raw, LABELS).description == (
        "Enter when the 20-day simple moving average crosses above the 100-day simple moving "
        "average. Exit when the close is below the prior 20-day low. Stop out 8% below the entry "
        "price. Exit after at most 20 days. Trades A02, equally weighted, at 100% of each slot."
    )


def test_sampled_strategies_compile_and_canonicalization_is_stable() -> None:
    rng = random.Random(0)
    for _ in range(200):
        compiled = sample_strategy(rng, LABELS)
        again = compile_strategy(compiled.strategy.model_dump(mode="json"), LABELS)
        assert again.fingerprint == compiled.fingerprint
