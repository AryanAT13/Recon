"""Agent-free baseline: random strategies through the same checks and the same trial count."""

import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from recon.anonymize import Anonymizer
from recon.config import derive_seed
from recon.data.manifest import read_manifest
from recon.evaluator.client import EvaluatorClient, EvaluatorError
from recon.judge.assess import assess, holdout_check
from recon.ledger import Ledger
from recon.strategy.sample import CLASSIC, sample_strategy


def run_baseline(
    home: Path,
    ledger: Ledger,
    snapshot: str,
    run_id: str,
    seed: int,
    n: int,
    use_holdout: bool = False,
    menu: Sequence[str] = CLASSIC,
) -> dict[str, Any]:
    """Every draw is keyed, so rerunning an interrupted baseline continues where it stopped."""
    labels = Anonymizer(read_manifest(home, snapshot).tickers, seed).labels
    rng = random.Random(derive_seed(seed, "baseline", run_id))
    stages: Counter[str] = Counter()
    objections: Counter[str] = Counter()
    holdout: Counter[str] = Counter()
    with EvaluatorClient(home, snapshot, seed, run_id) as client:
        for i in range(1, n + 1):
            drawn = sample_strategy(rng, labels, menu)
            raw = drawn.strategy.model_dump(mode="json", exclude_none=True)
            step = f"{run_id}/b{i}"
            result = assess(ledger, run_id, client, raw, labels, step=step)
            if result["decision"] is None:
                stages[result["stage"]] += 1
                continue
            stages["gate_passed"] += result["gate"]["passed"]
            objections.update(o["code"] for o in result["objections"])
            action = result["decision"]["action"]
            stages[f"decision_{action}"] += 1
            if use_holdout and action == "approve":
                try:
                    answer = holdout_check(
                        ledger, run_id, client, raw, labels, key=f"{step}/holdout"
                    )
                    holdout[answer["verdict"]] += 1
                except EvaluatorError as exc:
                    holdout[f"refused: {exc}"] += 1
    return {
        "run": run_id,
        "snapshot": snapshot,
        "tried": n,
        "stages": dict(stages),
        "objections": dict(objections),
        "holdout": dict(holdout),
    }
