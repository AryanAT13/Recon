"""Proves each day's signals use only data available by that day."""

from typing import Any

import numpy as np

from recon.config import derive_seed
from recon.evaluator.indicators import compute, truth
from recon.evaluator.market import Market
from recon.strategy.language import Strategy, indicators


def cut_points(n_days: int) -> list[int]:
    candidates = (5, 20, 60, 120, 250, n_days // 4, n_days // 2, 3 * n_days // 4, n_days - 2)
    return sorted({c for c in candidates if 0 < c < n_days - 1})


def _series(strategy: Strategy, m: Market) -> dict[str, np.ndarray]:
    values = {
        ind.model_dump_json(exclude_none=True): compute(m, ind).to_numpy()
        for ind in indicators(strategy)
    }
    values["entry"] = truth(m, strategy.entry)
    if strategy.exit is not None:
        values["exit"] = truth(m, strategy.exit)
    return values


def check_causality(strategy: Strategy, m: Market, seed: int) -> dict[str, Any]:
    full = _series(strategy, m)
    rng = np.random.default_rng(derive_seed(seed, "causality"))
    violations = []
    for cut in cut_points(m.n_days):
        variants = {"truncated": m.truncate(cut + 1), "future_noise": m.with_noise_after(cut, rng)}
        for test, variant in variants.items():
            for name, values in _series(strategy, variant).items():
                expected, actual = full[name][: cut + 1], values[: cut + 1]
                same = np.isclose(expected, actual, rtol=1e-9, atol=1e-12, equal_nan=True)
                if not same.all():
                    first_day = int(np.argwhere(~same)[0][0])
                    violations.append({"series": name, "test": test, "cut": cut, "day": first_day})
    return {"passed": not violations, "cuts": cut_points(m.n_days), "violations": violations[:20]}
