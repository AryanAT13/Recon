import json
from pathlib import Path

import numpy as np
import pytest
from conftest import UNIVERSE, make_market

from recon.anonymize import LeakLint
from recon.data.manifest import Manifest
from recon.evaluator.client import EvaluatorClient, EvaluatorCrashed, EvaluatorError, recorded_call
from recon.evaluator.market import Market
from recon.evaluator.stats import (
    TOOLS,
    correlation_structure,
    market_regimes,
    return_autocorrelation,
)
from recon.ledger import Ledger


def _panel(returns: np.ndarray) -> Market:
    return make_market(100 * np.exp(np.cumsum(returns, axis=0)))


def test_autocorrelation_detects_continuation_and_reversal() -> None:
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, (3000, 4))
    for phi, sign in ((0.3, 1), (-0.3, -1)):
        r = noise.copy()
        for t in range(1, len(r)):
            r[t] += phi * r[t - 1]
        one_day = return_autocorrelation(_panel(r), horizons=[1])["1d"]
        assert np.sign(one_day["median"]) == sign
        assert one_day["share_positive"] == (1.0 if sign > 0 else 0.0)


def test_correlation_structure_reflects_common_factor() -> None:
    rng = np.random.default_rng(1)
    independent = rng.normal(0, 0.01, (2000, 5))
    common = independent + rng.normal(0, 0.02, (2000, 1))
    assert abs(correlation_structure(_panel(independent))["pairwise_corr"]["mean"]) < 0.05
    assert correlation_structure(_panel(common))["first_component_share"] > 0.7


def test_market_regimes_partition_the_window() -> None:
    segments = market_regimes(_panel(np.zeros((401, 3))), segments=4)["segments"]
    assert segments[0]["day_start"] == 1 and segments[-1]["day_end"] == 400
    assert all(s["annualized_return"] == 0 for s in segments)


def test_tool_arguments_are_bounded() -> None:
    panel = _panel(np.zeros((100, 2)))
    with pytest.raises(ValueError):
        return_autocorrelation(panel, horizons=[1, 500])
    with pytest.raises(ValueError):
        market_regimes(panel, segments=50)


def test_evaluator_process_serves_every_tool(snapshot: Manifest, home: Path) -> None:
    lint = LeakLint(UNIVERSE)
    with EvaluatorClient(home, snapshot.id, seed=7) as client:
        assert client.call("ping") == {"ok": True}
        assert client.call("universe_summary")["n_assets"] == len(UNIVERSE)
        for tool in TOOLS:
            result = client.call(tool)
            assert lint.findings(json.dumps(result)) == []


def test_evaluator_sees_only_the_dev_window(snapshot: Manifest, home: Path) -> None:
    with EvaluatorClient(home, snapshot.id, seed=7) as client:
        assert client.call("universe_summary")["n_days"] == int(snapshot.n_days * 0.70)


def test_evaluator_reports_errors_without_dying(snapshot: Manifest, home: Path) -> None:
    with EvaluatorClient(home, snapshot.id, seed=7) as client:
        with pytest.raises(EvaluatorError, match="unknown method"):
            client.call("read_holdout")
        with pytest.raises(EvaluatorError, match="ValueError"):
            client.call("market_regimes", segments=99)
        assert client.call("ping") == {"ok": True}


def test_evaluator_crash_is_detected(home: Path) -> None:
    with (
        EvaluatorClient(home, "missing-snapshot", seed=7) as client,
        pytest.raises(EvaluatorCrashed),
    ):
        client.call("ping")


def test_recorded_call_lands_in_ledger(snapshot: Manifest, home: Path, tmp_path: Path) -> None:
    with Ledger(tmp_path / "ledger.db") as ledger, EvaluatorClient(home, snapshot.id, 7) as client:
        event = recorded_call(ledger, "run-1", client, "return_autocorrelation", horizons=[1, 5])
        assert event.kind == "tool_call"
        assert set(event.payload["result"]) == {"1d", "5d"}
        assert ledger.verify() == 1


def test_backtest_requires_a_passed_causality_check(snapshot: Manifest, home: Path) -> None:
    strategy = json.loads(Path("configs/strategies/trend_sma_cross.json").read_text())
    with EvaluatorClient(home, snapshot.id, seed=7) as client:
        with pytest.raises(EvaluatorError, match="causality"):
            client.call("backtest", strategy=strategy)
        report = client.call("check_causality", strategy=strategy)
        assert report["passed"]
        result = client.call("backtest", strategy=strategy)
        assert result["fingerprint"] == report["fingerprint"]
        assert result["days"] == len(result["daily_returns"]) == int(snapshot.n_days * 0.70)


def test_evaluator_recompiles_and_rejects_malformed_strategies(
    snapshot: Manifest, home: Path
) -> None:
    with (
        EvaluatorClient(home, snapshot.id, seed=7) as client,
        pytest.raises(EvaluatorError, match="CompileFailed"),
    ):
        client.call("check_causality", strategy={"family": "trend"})
