import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from recon.agents import quant
from recon.agents.base import AgentContext
from recon.anonymize import LeakLint
from recon.config import ModelConfig, RunSpec
from recon.data.manifest import Manifest, WindowFractions
from recon.data.snapshot import freeze
from recon.evaluator.market import Market
from recon.ledger import Ledger
from recon.llm.cassette import Cassette
from recon.llm.providers import Completion, Provider, Request
from recon.llm.router import ModelRouter
from recon.orchestrator.graph import compiled, drive, exclusive, open_services, start_record, thread
from recon.orchestrator.progress import run_status

UNIVERSE = {
    "AAPL": ["Apple"],
    "MSFT": ["Microsoft"],
    "JPM": ["JPMorgan"],
    "XOM": ["Exxon"],
    "KO": ["Coca-Cola"],
    "V": ["Visa"],
}


def make_prices(n_days: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", periods=n_days)
    frames = []
    for ticker in UNIVERSE:
        close = 50 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n_days)))
        open_ = close * np.exp(rng.normal(0, 0.003, n_days))
        spread = np.abs(rng.normal(0, 0.004, n_days))
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": ticker,
                    "open": open_,
                    "high": np.maximum(open_, close) * (1 + spread),
                    "low": np.minimum(open_, close) * (1 - spread),
                    "close": close,
                    "volume": rng.lognormal(14, 0.3, n_days),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def make_market(
    close: np.ndarray, open_: np.ndarray | None = None, volume: np.ndarray | None = None
) -> Market:
    """Wide test market from arrays shaped (days, assets); highs and lows hug open and close."""
    close = np.asarray(close, dtype=float)
    open_ = close if open_ is None else np.asarray(open_, dtype=float)
    volume = np.full(close.shape, 1e6) if volume is None else np.asarray(volume, dtype=float)
    labels = [f"A{i:02d}" for i in range(1, close.shape[1] + 1)]

    def frame(values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, columns=labels)

    return Market(
        open=frame(open_),
        high=frame(np.maximum(open_, close)),
        low=frame(np.minimum(open_, close)),
        close=frame(close),
        volume=frame(volume),
    )


@pytest.fixture
def home(tmp_path: Path) -> Path:
    return tmp_path / "var"


@pytest.fixture
def snapshot(home: Path) -> Manifest:
    return freeze(
        make_prices(),
        name="test",
        universe=UNIVERSE,
        windows=WindowFractions(),
        kind="synthetic",
        source="test fixture",
        home=home,
    )


class ScriptedProvider:
    """Stands in for a hosted model: returns queued replies, or replies chosen by role."""

    def __init__(self, name: str = "gemini", replies: list[object] | None = None) -> None:
        self.name = name
        self.replies = list(replies or [])
        self.by_role: dict[str, list[object]] = {}
        self.requests: list[Request] = []

    def complete(self, model: str, request: Request) -> Completion:
        self.requests.append(request)
        queue = next(
            (
                q
                for role, q in self.by_role.items()
                if request.system.startswith(f"You are the {role}")
            ),
            self.replies,
        )
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return Completion(text, 100, 50)


MODEL_CONFIG = ModelConfig.model_validate(
    {
        "profiles": {
            "main": {"provider": "gemini", "model": "main-model"},
            "spare": {"provider": "cloudflare", "model": "spare-model"},
        },
        "primary": "main",
        "backup": "spare",
        "min_interval_s": {"gemini": 0, "cloudflare": 0},
        "retry": {"max_attempts": 2, "base_delay_s": 0},
    }
)


def scripted_router(
    primary: ScriptedProvider,
    backup: ScriptedProvider | None = None,
    cassette: Cassette | None = None,
) -> ModelRouter:
    providers: dict[str, Provider] = {"gemini": primary}
    if backup is not None:
        providers["cloudflare"] = backup
    config = MODEL_CONFIG if backup else MODEL_CONFIG.model_copy(update={"backup": None})
    return ModelRouter(
        config, cassette or Cassette(None, "live"), providers=providers, sleep=lambda _: None
    )


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    with Ledger(tmp_path / "ledger.db") as opened:
        yield opened


def agent_context(ledger: Ledger, provider: ScriptedProvider) -> AgentContext:
    return AgentContext(ledger, "r1", scripted_router(provider), LeakLint(UNIVERSE))


REVISION = {
    "family": "breakout",
    "entry": {"op": "gt", "left": {"ind": "close"}, "right": {"ind": "highest", "window": 20}},
    "exit": {"op": "lt", "left": {"ind": "close"}, "right": {"ind": "lowest", "window": 10}},
    "atr_stop": 2,
}
OBJECTION = re.compile(r"^- ([a-z_]+) \((?:low|medium|high|severe)\):", re.M)


class Desk(ScriptedProvider):
    """Replies chosen from the prompt alone, so a resumed run hears exactly the same answers."""

    def complete(self, model: str, request: Request) -> Completion:
        self.requests.append(request)
        reply: dict[str, Any]
        if request.system.startswith("You are the Quant"):
            reply = {
                "action": "propose",
                "family": "breakout",
                "thesis": "Breakouts above the prior high continue.",
                "strategy": quant.TEMPLATES["breakout"],
            }
            if "revise your last strategy" in request.prompt:
                codes = OBJECTION.findall(request.prompt.split("Objections", 1)[1])
                reply["strategy"] = REVISION
                reply["responses"] = [
                    {"code": c, "response": "Shorter windows give more trades."} for c in codes
                ]
        elif request.system.startswith("You are the Risk Manager"):
            reply = {"objections": [], "veto": False}
        else:
            return Completion("not json", 100, 50)
        return Completion(json.dumps(reply), 100, 50)


@pytest.fixture
def desk(monkeypatch: pytest.MonkeyPatch) -> Desk:
    provider = Desk()
    monkeypatch.setattr("recon.llm.router.build_provider", lambda name, retry: provider)
    return provider


def write_spec(directory: Path, snapshot: str, autonomy: str = "benchmark") -> Path:
    models = directory / "models.yaml"
    models.write_text(yaml.safe_dump(MODEL_CONFIG.model_dump(mode="json")))
    spec = {
        "snapshot": snapshot,
        "seed": 7,
        "autonomy": autonomy,
        "brief": {"allowed_families": ["breakout", "trend"]},
        "budgets": {"max_cycles": 2, "max_rounds": 2, "max_strategies": 10},
        "models": str(models),
    }
    path = directory / f"run-{autonomy}.yaml"
    path.write_text(yaml.safe_dump(spec))
    return path


def begin(home: Path, run: str, spec_path: Path) -> None:
    spec = RunSpec.model_validate(yaml.safe_load(spec_path.read_text()))
    with Ledger(home / "ledger.db") as ledger:
        start_record(ledger, run, spec, MODEL_CONFIG)


def go(home: Path, run: str, **kwargs: Any) -> str:
    with exclusive(home, run), open_services(home, run, "live") as s, compiled(home) as graph:
        payload = None if graph.get_state(thread(run)).created_at else {}
        drive(graph, s, payload, **kwargs)
        return run_status(s.ledger, home, run)
