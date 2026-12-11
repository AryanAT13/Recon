from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from conftest import make_market

from recon.data.worlds import reference_strategy
from recon.evaluator.holdout import HoldoutPolicy, SealedWindows
from recon.evaluator.market import Market
from recon.ledger import Ledger
from recon.strategy.compiler import Compiled, compile_strategy

ALWAYS_PASS = HoldoutPolicy(
    min_edge=-100, retain=0, noise=0, queries_per_run=2, queries_per_snapshot=3
)
ALWAYS_FAIL = replace(ALWAYS_PASS, min_edge=100)
FULL = make_market(100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, (500, 3)), 0)))


def window(n: int) -> tuple[Market, int]:
    return FULL.truncate(n), 300


def sealed(tmp_path: Path, policy: HoldoutPolicy, run: str = "r1") -> SealedWindows:
    return SealedWindows(
        vault_path=tmp_path / "vault.db",
        snapshot_id="snap",
        run_id=run,
        seed=7,
        dev=FULL.truncate(300),
        through_holdout=lambda: window(420),
        through_blind=lambda: window(500),
        policy=policy,
    )


def strategy(lookback: int) -> Compiled:
    return compile_strategy(reference_strategy(lookback), FULL.labels)


def test_holdout_answers_only_pass_or_fail_and_records_numbers_in_vault(tmp_path: Path) -> None:
    answer = sealed(tmp_path, ALWAYS_PASS).holdout(strategy(5))
    assert set(answer) == {"fingerprint", "verdict", "queries_left_run", "queries_left_snapshot"}
    assert answer["verdict"] == "pass"
    assert sealed(tmp_path, ALWAYS_FAIL).holdout(strategy(6))["verdict"] == "fail"
    with Ledger(tmp_path / "vault.db", readonly=True) as vault:
        (first, _) = vault.events(kind="holdout_query")
    assert {"dev_edge", "holdout_edge", "noise", "bar"} <= set(first.payload)


def test_repeat_questions_get_the_same_answer_for_free(tmp_path: Path) -> None:
    windows = sealed(tmp_path, ALWAYS_PASS)
    first = windows.holdout(strategy(5))
    again = sealed(tmp_path, ALWAYS_FAIL).holdout(strategy(5))
    assert again["verdict"] == first["verdict"] == "pass"
    assert again["queries_left_run"] == first["queries_left_run"] == 1


def test_query_budgets_per_run_and_per_snapshot(tmp_path: Path) -> None:
    run1 = sealed(tmp_path, ALWAYS_PASS, "r1")
    run1.holdout(strategy(5))
    run1.holdout(strategy(6))
    with pytest.raises(PermissionError, match="this run"):
        run1.holdout(strategy(7))
    sealed(tmp_path, ALWAYS_PASS, "r2").holdout(strategy(7))
    with pytest.raises(PermissionError, match="this snapshot"):
        sealed(tmp_path, ALWAYS_PASS, "r3").holdout(strategy(8))


def test_final_exam_needs_a_holdout_pass_and_runs_once(tmp_path: Path) -> None:
    sealed(tmp_path, ALWAYS_FAIL).holdout(strategy(6))
    with pytest.raises(PermissionError, match="holdout-passing"):
        sealed(tmp_path, ALWAYS_PASS).final_exam(strategy(6))

    windows = sealed(tmp_path, ALWAYS_PASS)
    windows.holdout(strategy(5))
    exam = windows.final_exam(strategy(5))
    assert exam["days"] == 200
    assert "limited statistical power" in exam["caveat"]
    with pytest.raises(PermissionError, match="already been taken"):
        sealed(tmp_path, ALWAYS_PASS, "r2").final_exam(strategy(5))
