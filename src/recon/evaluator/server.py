"""Evaluator process: the only process that loads prices. Speaks JSON lines on stdin/stdout."""

import argparse
import json
import logging
import sys
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from pathlib import Path
from typing import Any, TextIO

import pandas as pd

from recon.anonymize import Anonymizer
from recon.data.manifest import WindowName, read_manifest
from recon.data.snapshot import load_prices
from recon.evaluator.backtest import backtest
from recon.evaluator.causality import check_causality
from recon.evaluator.holdout import SealedWindows
from recon.evaluator.market import Market
from recon.evaluator.stats import TOOLS
from recon.strategy.compiler import Compiled, CompileFailed, compile_strategy

log = logging.getLogger("recon.evaluator")


def handle(tools: Mapping[str, Callable[..., Any]], line: str) -> dict[str, Any]:
    request_id = None
    try:
        request = json.loads(line)
        request_id = request.get("id")
        method, params = request["method"], request.get("params", {})
        if method not in tools:
            raise LookupError(f"unknown method {method!r}")
        return {"id": request_id, "result": tools[method](**params)}
    except Exception as exc:
        if not isinstance(exc, PermissionError | CompileFailed):
            log.exception("request failed")
        return {"id": request_id, "error": {"type": type(exc).__name__, "message": str(exc)}}


def serve(tools: Mapping[str, Callable[..., Any]], lines: Iterable[str], out: TextIO) -> None:
    for line in lines:
        out.write(json.dumps(handle(tools, line), allow_nan=False) + "\n")
        out.flush()


def vault_path(home: Path, snapshot_id: str) -> Path:
    return home / "vault" / f"{snapshot_id}.db"


def build_tools(
    home: Path, snapshot_id: str, seed: int, run_id: str
) -> dict[str, Callable[..., Any]]:
    manifest = read_manifest(home, snapshot_id)
    anonymizer = Anonymizer(manifest.tickers, seed)
    market = Market.from_prices(load_prices(home, snapshot_id, "dev"), anonymizer)
    proven_causal: set[str] = set()

    def through(window: WindowName) -> tuple[Market, int]:
        prices = load_prices(home, snapshot_id)
        bounds = manifest.windows[window]
        prices = prices[prices["date"] <= pd.Timestamp(bounds.end)]
        start = int((prices["date"].drop_duplicates() < pd.Timestamp(bounds.start)).sum())
        return Market.from_prices(prices, anonymizer), start

    sealed = SealedWindows(
        vault_path(home, snapshot_id),
        snapshot_id,
        run_id,
        seed,
        market,
        through_holdout=lambda: through("holdout"),
        through_blind=lambda: through("blind"),
    )

    def proven(strategy: dict[str, Any]) -> Compiled:
        compiled = compile_strategy(strategy, market.labels)
        if compiled.fingerprint not in proven_causal:
            raise PermissionError("strategy has not passed the causality check")
        return compiled

    def causality(strategy: dict[str, Any]) -> dict[str, Any]:
        compiled = compile_strategy(strategy, market.labels)
        report = check_causality(compiled.strategy, market, seed)
        if report["passed"]:
            proven_causal.add(compiled.fingerprint)
        return {"fingerprint": compiled.fingerprint, **report}

    def run_backtest(strategy: dict[str, Any]) -> dict[str, Any]:
        compiled = proven(strategy)
        return {"fingerprint": compiled.fingerprint, **backtest(compiled.strategy, market)}

    tools: dict[str, Callable[..., Any]] = {"ping": lambda: {"ok": True}}
    tools.update({name: partial(fn, market) for name, fn in TOOLS.items()})
    tools.update(
        {
            "check_causality": causality,
            "backtest": run_backtest,
            "holdout_check": lambda strategy: sealed.holdout(proven(strategy)),
            "final_exam": lambda strategy: sealed.final_exam(proven(strategy)),
        }
    )
    return tools


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="recon-evaluator")
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run", default="adhoc")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    protocol_out = sys.stdout
    sys.stdout = sys.stderr  # stray prints must never corrupt the protocol
    tools = build_tools(args.home, args.snapshot, args.seed, args.run)
    serve(tools, sys.stdin, protocol_out)


if __name__ == "__main__":
    main()
