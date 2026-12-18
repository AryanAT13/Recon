"""Statistical Gatekeeper: could this edge have appeared by luck, given everything tried?"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np

from recon.config import derive_seed
from recon.ledger import Ledger

EULER_GAMMA = 0.5772156649
YEAR = 252
BACKTEST_EVENT = "backtest"
_NORMAL = NormalDist()


@dataclass(frozen=True)
class GatePolicy:
    min_trades: int = 30
    max_drawdown: float = -0.35
    min_positive_years: float = 0.6
    min_sharpe_at_2x_costs: float = 0.0
    dsr_confidence: float = 0.95
    reality_check_alpha: float = 0.05
    bootstrap_samples: int = 500
    mean_block_days: int = 10


def active_returns(result: dict[str, Any]) -> np.ndarray:
    """Return beyond holding the basket at the strategy's average exposure; timing still counts."""
    daily = np.asarray(result["daily_returns"], dtype=float)
    benchmark = np.asarray(result["benchmark_returns"], dtype=float)
    return np.asarray(daily - (result["exposure"] or 0.0) * benchmark)


def trials_from_ledger(
    ledger: Ledger, snapshot: str, before: int | None = None
) -> dict[str, np.ndarray]:
    """Active returns of every distinct strategy backtested on this snapshot across all runs."""
    return {
        e.payload["key"]: active_returns(e.payload["result"])
        for e in ledger.events(kind=BACKTEST_EVENT)
        if e.payload["snapshot"] == snapshot and (before is None or e.seq < before)
    }


def _check(name: str, value: float | None, threshold: float, at_least: bool) -> dict[str, Any]:
    ok = value is not None and (value >= threshold if at_least else value > threshold)
    return {"name": name, "value": value, "threshold": threshold, "passed": ok}


def structural_checks(result: dict[str, Any], policy: GatePolicy) -> list[dict[str, Any]]:
    metrics, benchmark = result["metrics"], result["benchmark"]
    return [
        _check("enough_trades", result["trades"]["count"], policy.min_trades, True),
        _check("tolerable_drawdown", metrics["max_drawdown"], policy.max_drawdown, True),
        _check("beats_buy_and_hold", metrics["sharpe"], benchmark["sharpe"] or 0.0, False),
        _check(
            "positive_in_most_years",
            result["share_positive_years"],
            policy.min_positive_years,
            True,
        ),
        _check(
            "survives_higher_costs",
            result["cost_sensitivity"]["2x"],
            policy.min_sharpe_at_2x_costs,
            False,
        ),
    ]


def _sharpe(returns: np.ndarray) -> float:
    std = returns.std(ddof=1)
    return float(returns.mean() / std) if std > 0 else 0.0


def expected_max_sharpe(n_trials: int, variance: float) -> float:
    """Expected best per-period Sharpe among n unskilled trials (Bailey & Lopez de Prado)."""
    if n_trials <= 1:
        return 0.0
    first = _NORMAL.inv_cdf(1 - 1 / n_trials)
    second = _NORMAL.inv_cdf(1 - 1 / (n_trials * math.e))
    return math.sqrt(variance) * ((1 - EULER_GAMMA) * first + EULER_GAMMA * second)


def _spread(returns: np.ndarray, sr: float) -> float:
    """Variance of the Sharpe estimate times T - 1, allowing for skew and fat tails."""
    z_scores = (returns - returns.mean()) / returns.std(ddof=1)
    skew, kurtosis = float((z_scores**3).mean()), float((z_scores**4).mean())
    return max(1 - skew * sr + (kurtosis - 1) / 4 * sr**2, 1e-12)


def sharpe_error(returns: np.ndarray) -> float:
    """Annualized standard error of the Sharpe ratio, as used by the deflated Sharpe."""
    if returns.std(ddof=1) == 0:
        return 0.0
    return math.sqrt(_spread(returns, _sharpe(returns)) / (len(returns) - 1) * YEAR)


def deflated_sharpe(returns: np.ndarray, n_trials: int) -> dict[str, Any]:
    """Probability the true Sharpe beats the best expected from luck across all trials."""
    t = len(returns)
    if returns.std(ddof=1) == 0:
        return {
            "sharpe": 0.0,
            "luck_sharpe": None,
            "n_trials": n_trials,
            "probability": 0.0,
        }
    sr = _sharpe(returns)
    # under the null each trial's Sharpe is pure sampling noise with variance ~1/T
    luck = expected_max_sharpe(n_trials, 1 / t)
    z = (sr - luck) * math.sqrt(t - 1) / math.sqrt(_spread(returns, sr))
    return {
        "sharpe": round(sr * math.sqrt(YEAR), 4),
        "luck_sharpe": round(luck * math.sqrt(YEAR), 4),
        "n_trials": n_trials,
        "probability": round(_NORMAL.cdf(z), 6),
    }


def bootstrap_weights(days: int, samples: int, mean_block: int, seed: int) -> np.ndarray:
    """Stationary-bootstrap resamples as day counts, shape (samples, days)."""
    rng = np.random.default_rng(seed)
    restart = rng.random((samples, days)) < 1 / mean_block
    jumps = rng.integers(0, days, (samples, days))
    index = np.empty((samples, days), dtype=np.int64)
    index[:, 0] = jumps[:, 0]
    for t in range(1, days):
        index[:, t] = np.where(restart[:, t], jumps[:, t], (index[:, t - 1] + 1) % days)
    weights = np.zeros((samples, days))
    np.add.at(weights, (np.arange(samples)[:, None], index), 1.0)
    return weights


def null_maxima(active: np.ndarray, policy: GatePolicy, seed: int) -> np.ndarray:
    """Best t-statistic among all trials in each resample, with every real edge removed."""
    days = active.shape[1]
    weights = bootstrap_weights(days, policy.bootstrap_samples, policy.mean_block_days, seed)
    centered = active - active.mean(axis=1, keepdims=True)
    boot_t = math.sqrt(days) * (centered @ weights.T / days) / active.std(axis=1, ddof=1)[:, None]
    return np.asarray(boot_t.max(axis=0))


def reality_check(
    candidate: np.ndarray, trials: np.ndarray, policy: GatePolicy, seed: int
) -> dict[str, Any]:
    """White-style test: does the candidate beat the luckiest of all trials under the null?"""
    days = trials.shape[1]
    stds = trials.std(axis=1, ddof=1)
    active = trials[stds > 0]
    if candidate.std(ddof=1) == 0 or len(active) == 0:
        return {"t_stat": 0.0, "p_value": 1.0, "trials": len(active)}
    stat = math.sqrt(days) * candidate.mean() / candidate.std(ddof=1)
    beaten = int((null_maxima(active, policy, seed) >= stat).sum())
    p_value = (1 + beaten) / (policy.bootstrap_samples + 1)
    return {"t_stat": round(stat, 4), "p_value": round(p_value, 4), "trials": len(active)}


def failed_checks(verdict: Mapping[str, Any], policy: GatePolicy = GatePolicy()) -> list[str]:
    """Names of every check a gate verdict failed, the two luck tests included."""
    names = [c["name"] for c in verdict["checks"] if not c["passed"]]
    if verdict["deflated_sharpe"]["probability"] < policy.dsr_confidence:
        names.append("luck_deflated_sharpe")
    if verdict["reality_check"]["p_value"] > policy.reality_check_alpha:
        names.append("luck_reality_check")
    return names


def gate(
    result: dict[str, Any],
    key: str,
    trials: Mapping[str, np.ndarray],
    seed: int,
    policy: GatePolicy = GatePolicy(),
) -> dict[str, Any]:
    """`trials` holds every distinct strategy tried on this snapshot, the candidate included."""
    returns = trials[key]
    checks = structural_checks(result, policy)
    dsr = deflated_sharpe(returns, len(trials))
    rc = reality_check(returns, np.vstack(list(trials.values())), policy, derive_seed(seed, "gate"))
    reasons = [
        f"{c['name']} failed ({c['value']} vs {c['threshold']})" for c in checks if not c["passed"]
    ]
    if dsr["probability"] < policy.dsr_confidence:
        reasons.append(
            f"deflated Sharpe confidence {dsr['probability']:.3f} < {policy.dsr_confidence} "
            f"after {dsr['n_trials']} trials"
        )
    if rc["p_value"] > policy.reality_check_alpha:
        reasons.append(f"could be the luckiest of {rc['trials']} trials (p={rc['p_value']})")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "checks": checks,
        "deflated_sharpe": dsr,
        "reality_check": rc,
    }
