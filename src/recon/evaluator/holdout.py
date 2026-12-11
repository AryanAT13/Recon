"""Sealed access to the holdout and blind windows. Holdout answers are pass/fail only."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from recon.config import derive_seed
from recon.evaluator.backtest import backtest
from recon.evaluator.market import Market
from recon.ledger import Event, Ledger
from recon.strategy.compiler import Compiled, trial_key

EXAM_CAVEAT = (
    "The blind window is short, so this single out-of-sample result has limited statistical power."
)
WindowLoader = Callable[[], tuple[Market, int]]


@dataclass(frozen=True)
class HoldoutPolicy:
    """Judged on edge (Sharpe minus same-basket buy-and-hold Sharpe), so market drift can't pass."""

    min_edge: float = 0.2
    retain: float = 0.3
    noise: float = 0.15
    queries_per_run: int = 5
    queries_per_snapshot: int = 40

    def bar(self, dev_edge: float) -> float:
        return max(self.min_edge, self.retain * dev_edge)


def edge(result: dict[str, Any]) -> float:
    return (result["metrics"]["sharpe"] or 0.0) - (result["benchmark"]["sharpe"] or 0.0)


def noise_draw(snapshot_id: str, key: str, policy: HoldoutPolicy) -> float:
    """Fixed per strategy and snapshot, so asking again reveals nothing new."""
    seed = derive_seed(0, "holdout", snapshot_id, key)
    return float(np.random.default_rng(seed).laplace(0, policy.noise))


@dataclass(frozen=True)
class SealedWindows:
    """Owns the vault. Numbers from the holdout window never leave this class."""

    vault_path: Path
    snapshot_id: str
    run_id: str
    seed: int
    dev: Market
    through_holdout: WindowLoader
    through_blind: WindowLoader
    policy: HoldoutPolicy = HoldoutPolicy()

    def holdout(self, compiled: Compiled) -> dict[str, Any]:
        key = trial_key(compiled, self.seed)
        with Ledger(self.vault_path) as vault:
            queries = list(vault.events(kind="holdout_query"))
            for event in queries:
                if event.payload["key"] == key:
                    return self._answer(event.payload["verdict"], compiled, queries)
            if sum(e.run_id == self.run_id for e in queries) >= self.policy.queries_per_run:
                raise PermissionError("holdout budget for this run is spent")
            if len(queries) >= self.policy.queries_per_snapshot:
                raise PermissionError("holdout budget for this snapshot is spent")

            market, start = self.through_holdout()
            dev_edge = edge(backtest(compiled.strategy, self.dev))
            holdout_edge = edge(backtest(compiled.strategy, market, start))
            draw = noise_draw(self.snapshot_id, key, self.policy)
            bar = self.policy.bar(dev_edge)
            passed = holdout_edge + draw >= bar
            event = vault.append(
                self.run_id,
                "holdout_query",
                {
                    "key": key,
                    "dev_edge": dev_edge,
                    "holdout_edge": holdout_edge,
                    "noise": draw,
                    "bar": bar,
                    "verdict": "pass" if passed else "fail",
                },
            )
        return self._answer(event.payload["verdict"], compiled, [*queries, event])

    def _answer(self, verdict: str, compiled: Compiled, queries: list[Event]) -> dict[str, Any]:
        used_by_run = sum(e.run_id == self.run_id for e in queries)
        return {
            "fingerprint": compiled.fingerprint,
            "verdict": verdict,
            "queries_left_run": max(0, self.policy.queries_per_run - used_by_run),
            "queries_left_snapshot": max(0, self.policy.queries_per_snapshot - len(queries)),
        }

    def final_exam(self, compiled: Compiled) -> dict[str, Any]:
        """Single use per snapshot, and only for a strategy that passed the holdout."""
        key = trial_key(compiled, self.seed)
        with Ledger(self.vault_path) as vault:
            if any(vault.events(kind="final_exam")):
                raise PermissionError("the final exam for this snapshot has already been taken")
            if not any(
                e.payload["key"] == key and e.payload["verdict"] == "pass"
                for e in vault.events(kind="holdout_query")
            ):
                raise PermissionError("only a holdout-passing strategy may take the final exam")
            # recorded before the answer exists, so a crash still spends the exam
            vault.append(self.run_id, "final_exam", {"key": key}, key="final_exam")
            market, start = self.through_blind()
            result = backtest(compiled.strategy, market, start)
            answer = {
                "fingerprint": compiled.fingerprint,
                "days": result["days"],
                "metrics": result["metrics"],
                "benchmark": result["benchmark"],
                "caveat": EXAM_CAVEAT,
            }
            vault.append(self.run_id, "final_exam_result", answer)
        return answer
