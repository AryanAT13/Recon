"""The run lifecycle as a LangGraph state machine, checkpointed to SQLite after every step.

LangGraph owns routing, state and resume; the ledger stays the audit trail. Every step keys its
ledger events, so a step repeated after a crash reuses what it already recorded.
"""

import hashlib
import operator
import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, RetryPolicy, interrupt

from recon.agents import harvester, reporter
from recon.agents.base import AgentContext
from recon.agents.debate import CycleResult, PlatformError, run_cycle
from recon.agents.quant import QuantInput
from recon.agents.refs import render
from recon.anonymize import Anonymizer, LeakLint
from recon.config import ModelConfig, RunSpec
from recon.data.manifest import read_manifest
from recon.evaluator.client import EvaluatorClient, EvaluatorCrashed, EvaluatorError
from recon.judge.assess import holdout_check
from recon.ledger import Event, Ledger
from recon.llm.cassette import Cassette, Mode
from recon.llm.router import Meter, ModelRouter
from recon.orchestrator.memo import build_memo, consistency, reliability_facts, verify_claims
from recon.orchestrator.supervisor import lesson, resting, stop_reason

DRAFT, MEMO = "memo.draft.md", "memo.md"
STATUS = {"approve": "approved", "reject": "rejected", "skipped": "complete"}


class RunError(Exception):
    pass


class RunState(TypedDict, total=False):
    brief: list[str]
    evidence: list[int]
    cycles: Annotated[list[dict[str, Any]], operator.add]
    stop: str | None
    draft: int
    reliability: int
    verified: bool
    decision: str


@dataclass
class Services:
    """What the nodes work with; rebuilt from the ledger each time a run is opened."""

    home: Path
    run_id: str
    spec: RunSpec
    ledger: Ledger
    router: ModelRouter
    lint: LeakLint
    labels: list[str]
    max_repairs: int
    client: EvaluatorClient | None = None

    @property
    def run_dir(self) -> Path:
        return self.home / "runs" / self.run_id

    def agents(self) -> AgentContext:
        return AgentContext(self.ledger, self.run_id, self.router, self.lint, self.max_repairs)

    def evaluator(self) -> EvaluatorClient:
        """The live evaluator, restarted (and the restart recorded) if it died."""
        if self.client is not None and self.client.alive:
            return self.client
        if self.client is not None:
            self.client.close()
            self.ledger.append(self.run_id, "evaluator_restarted", {})
        self.client = EvaluatorClient(self.home, self.spec.snapshot, self.spec.seed, self.run_id)
        self.client.start()
        return self.client

    def record(self, kind: str, step: str, payload: dict[str, Any]) -> Event:
        """Appends once per step; a repeated step gets the original event back."""
        key = f"{self.run_id}/{step}"
        return self.ledger.find(key) or self.ledger.append(self.run_id, kind, payload, key=key)

    def fresh_meter(self) -> None:
        budgets = self.spec.budgets
        self.router.meter = Meter(budgets.max_model_calls_per_cycle, budgets.max_cost_per_cycle_usd)

    def close(self) -> None:
        if self.client is not None:
            self.client.close()


def harvest(state: RunState, runtime: Runtime[Services]) -> dict[str, Any]:
    s = runtime.context
    s.fresh_meter()
    step = f"{s.run_id}/harvest"
    calls = harvester.gather(s.ledger, s.run_id, s.evaluator(), step)
    brief = harvester.harvest(s.agents(), calls, s.spec.brief, step).value
    return {
        "brief": [render(o.text, s.ledger) for o in brief.observations],
        "evidence": sorted({c for o in brief.observations for c in o.cites}),
    }


def supervisor(state: RunState, runtime: Runtime[Services]) -> dict[str, Any]:
    s = runtime.context
    cycles = state.get("cycles", [])
    reason = stop_reason(cycles, s.spec.budgets, s.spec.brief.allowed_families)
    if reason is not None:
        s.record("run_stopped", "stopped", {"reason": reason, "cycles": len(cycles)})
    return {"stop": reason}


def _holdout(s: Services, client: EvaluatorClient, result: CycleResult, number: int) -> str:
    assert result.strategy is not None
    try:
        answer = holdout_check(
            s.ledger, s.run_id, client, result.strategy, s.labels, f"{s.run_id}/c{number}/holdout"
        )
    except EvaluatorCrashed:
        raise
    except (PermissionError, EvaluatorError) as exc:
        s.record("holdout_refused", f"c{number}/holdout-refused", {"reason": str(exc)})
        return "not tested"
    return str(answer["verdict"])


def cycle(state: RunState, runtime: Runtime[Services]) -> dict[str, Any]:
    s, budgets = runtime.context, runtime.context.spec.budgets
    cycles = state.get("cycles", [])
    number, used = len(cycles) + 1, sum(c["attempts"] for c in cycles)
    step = f"{s.run_id}/c{number}"
    s.fresh_meter()
    base = QuantInput(
        labels=s.labels,
        allowed=s.spec.brief.allowed_families,
        resting=sorted(resting(cycles)),
        brief=state["brief"],
        lessons=[c["lesson"] for c in cycles],
        strategies_left=budgets.max_strategies - used,
        cycles_left=budgets.max_cycles - len(cycles),
    )
    client = s.evaluator()
    rounds = min(budgets.max_rounds, budgets.max_strategies - used)
    result = run_cycle(s.agents(), client, base, rounds, state["evidence"], step)
    approved = result.outcome == "approved"
    holdout = _holdout(s, client, result, number) if approved else None
    summary = {
        "cycle": number,
        "family": result.family,
        "outcome": result.outcome,
        "attempts": len(result.rounds),
        "key": result.rounds[-1]["key"] if approved else None,
        "holdout": holdout,
        "calls": s.router.meter.calls,
        "cost_usd": round(s.router.meter.cost_usd, 6),
        "lesson": lesson(number, result.family, result.outcome, result.rounds, holdout),
    }
    return {"cycles": [s.record("cycle_end", f"c{number}/end", summary).payload]}


def report(state: RunState, runtime: Runtime[Services]) -> dict[str, Any]:
    s = runtime.context
    s.fresh_meter()
    facts = reporter.report_facts(s.ledger, s.run_id, key=f"{s.run_id}/report/facts")
    draft = reporter.report(s.agents(), facts, step=f"{s.run_id}/report")
    usage = reliability_facts(s.ledger, s.run_id)
    reliability = s.record("reliability", "report/reliability", usage)
    return {"draft": draft.event, "reliability": reliability.seq}


def verify(state: RunState, runtime: Runtime[Services]) -> dict[str, Any]:
    s = runtime.context
    draft = reporter.MemoDraft.model_validate(s.ledger.event(state["draft"]).payload["output"])
    blocks = build_memo(
        s.ledger,
        s.run_id,
        s.spec.snapshot,
        state.get("stop") or "",
        state.get("cycles", []),
        draft,
        state["reliability"],
    )
    claims = verify_claims(blocks, s.ledger, s.run_id)
    problems = claims.problems + consistency(s.ledger, s.run_id, s.spec.budgets)
    text = claims.text
    if problems:
        text += "\n## VERIFICATION FAILED\n\n" + "\n".join(f"- {p}" for p in problems) + "\n"
    s.run_dir.mkdir(parents=True, exist_ok=True)
    (s.run_dir / DRAFT).write_text(text)
    payload = {
        "ok": not problems,
        "problems": problems,
        "placeholders": claims.placeholders,
        "comparisons": claims.comparisons,
        "memo_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    return {"verified": s.record("verification", "verify", payload).payload["ok"]}


def approval(state: RunState, runtime: Runtime[Services]) -> dict[str, Any]:
    s = runtime.context
    if s.spec.autonomy == "benchmark":
        answer = {"decision": "skipped", "note": "benchmark autonomy skips the human gate"}
    else:
        answer = interrupt({"run": s.run_id, "memo": str(s.run_dir / DRAFT)})
    return {"decision": s.record("approval", "approval", answer).payload["decision"]}


def finish(state: RunState, runtime: Runtime[Services]) -> dict[str, Any]:
    s = runtime.context
    status = STATUS[state["decision"]] if state.get("verified") else "inconsistent"
    memo_sha = None
    if status in ("approved", "complete"):
        footer = {
            "approved": "Approved by a human reviewer.",
            "complete": "Benchmark autonomy: no human approval was sought.",
        }[status]
        text = (s.run_dir / DRAFT).read_text() + f"\n---\n\n{footer}\n"
        (s.run_dir / MEMO).write_text(text)
        memo_sha = hashlib.sha256(text.encode()).hexdigest()
    s.record("run_end", "end", {"status": status, "memo_sha256": memo_sha})
    return {}


def build_graph() -> StateGraph[RunState, Services, RunState, RunState]:
    graph = StateGraph(RunState, context_schema=Services)
    restart = RetryPolicy(max_attempts=3, initial_interval=1.0, retry_on=EvaluatorCrashed)
    graph.add_node("harvest", harvest, retry_policy=restart)
    graph.add_node("supervisor", supervisor)
    graph.add_node("cycle", cycle, retry_policy=restart)
    graph.add_node("report", report)
    graph.add_node("verify", verify)
    graph.add_node("approval", approval)
    graph.add_node("finish", finish)
    graph.add_edge(START, "harvest")
    graph.add_edge("harvest", "supervisor")
    graph.add_conditional_edges(
        "supervisor", lambda s: "report" if s.get("stop") else "cycle", ["report", "cycle"]
    )
    graph.add_edge("cycle", "supervisor")
    graph.add_edge("report", "verify")
    graph.add_conditional_edges(
        "verify", lambda s: "approval" if s["verified"] else "finish", ["approval", "finish"]
    )
    graph.add_edge("approval", "finish")
    graph.add_edge("finish", END)
    return graph


Graph = CompiledStateGraph[RunState, Services, RunState, RunState]


@contextmanager
def compiled(home: Path) -> Iterator[Graph]:
    home.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(home / "checkpoints.db", check_same_thread=False)
    try:
        yield build_graph().compile(checkpointer=SqliteSaver(conn))
    finally:
        conn.close()


def thread(run_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": run_id}}


def start_record(ledger: Ledger, run_id: str, spec: RunSpec, models: ModelConfig) -> Event:
    if ledger.find(f"{run_id}/start") is not None:
        raise RunError(f"run {run_id!r} already exists; use `recon run resume`")
    payload = {"spec": spec.model_dump(mode="json"), "models": models.model_dump(mode="json")}
    return ledger.append(run_id, "run_started", payload, key=f"{run_id}/start")


@contextmanager
def open_services(home: Path, run_id: str, mode: Mode) -> Iterator[Services]:
    """Rebuilds a run's services from what it recorded at start; refuses a corrupted ledger."""
    with Ledger(home / "ledger.db") as ledger:
        started = ledger.find(f"{run_id}/start")
        if started is None:
            raise RunError(f"no run named {run_id!r}")
        ledger.verify()
        spec = RunSpec.model_validate(started.payload["spec"])
        models = ModelConfig.model_validate(started.payload["models"])
        manifest = read_manifest(home, spec.snapshot)
        services = Services(
            home=home,
            run_id=run_id,
            spec=spec,
            ledger=ledger,
            router=ModelRouter(models, Cassette(home / "cassettes" / run_id, mode)),
            lint=LeakLint(manifest.universe),
            labels=Anonymizer(manifest.tickers, spec.seed).labels,
            max_repairs=models.max_repairs,
        )
        try:
            yield services
        finally:
            services.close()


def running_pid(home: Path, run_id: str) -> int | None:
    path = home / "runs" / run_id / "pid"
    if not path.exists():
        return None
    pid = int(path.read_text())
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        return pid
    return pid


@contextmanager
def exclusive(home: Path, run_id: str) -> Iterator[None]:
    """One process per run; a pid file left by a killed process is taken over."""
    if (pid := running_pid(home, run_id)) is not None and pid != os.getpid():
        raise RunError(f"run {run_id!r} is already running in process {pid}")
    path = home / "runs" / run_id / "pid"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def drive(
    graph: Graph,
    s: Services,
    payload: RunState | Command[Any] | None,
    on_update: Callable[[str, Any], None] = lambda node, values: None,
) -> None:
    """Runs until the graph ends, waits for approval, is paused, or a platform error halts it."""
    pause = s.run_dir / "pause"
    pause.unlink(missing_ok=True)
    try:
        updates = graph.stream(
            payload, thread(s.run_id), context=s, stream_mode="updates", durability="sync"
        )
        for update in updates:
            for node, values in update.items():
                on_update(node, values)
            if pause.exists():
                pause.unlink()
                s.ledger.append(s.run_id, "run_paused", {})
                return
    except PlatformError as exc:
        s.record("run_end", "end", {"status": "halted", "reason": str(exc)})


def status(ledger: Ledger, graph: Graph, home: Path, run_id: str) -> str:
    if (end := ledger.find(f"{run_id}/end")) is not None:
        return str(end.payload["status"])
    if ledger.find(f"{run_id}/start") is None:
        return "unknown"
    state = graph.get_state(thread(run_id))
    if state.interrupts:
        return "awaiting approval"
    if running_pid(home, run_id) not in (None, os.getpid()):
        return "running"
    if state.created_at is None:
        return "not started"
    pauses = [e.seq for e in ledger.events(run_id, "run_paused")]
    resumes = [e.seq for e in ledger.events(run_id, "run_resumed")]
    return "paused" if pauses and pauses[-1] > max(resumes, default=0) else "interrupted"
