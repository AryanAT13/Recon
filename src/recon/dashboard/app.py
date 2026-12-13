"""Read-only operator dashboard: it reads the ledger and memo files, never prices or the vault.

Approve and reject run the `recon run` command itself, so they behave exactly like the CLI.
"""

import os
import subprocess
import sys
from typing import Any, Literal

import pandas as pd
import streamlit as st

from recon.agents.refs import render
from recon.config import recon_home
from recon.ledger import Ledger
from recon.orchestrator import progress

HOME = recon_home()
LEDGER = HOME / "ledger.db"
REFRESH_S = 5
Color = Literal["gray", "orange", "red", "violet"]
SEVERITY: dict[str, Color] = {"low": "gray", "medium": "orange", "high": "red", "severe": "violet"}
VIEWS = ("Debate", "Strategies", "Memo", "Reliability", "All runs")


def model_written(fallback: bool = False) -> None:
    if fallback:
        st.badge("fallback (code)", icon=":material/rule:", color="gray")
    else:
        st.badge("model-written", icon=":material/smart_toy:", color="blue")


def decide(run: str, decision: str, note: str) -> subprocess.CompletedProcess[str]:
    """Runs `recon run approve|reject`: the same command, and so the same code path, as the CLI."""
    command = [sys.executable, "-m", "recon", "run", decision, "--run", run, "--note", note]
    env = os.environ | {"RECON_HOME": str(HOME)}
    return subprocess.run(command, capture_output=True, text=True, env=env, timeout=300)


def header(s: progress.Summary) -> None:
    b = s.spec.budgets
    status, calls, _ = st.columns([2, 1, 2])
    status.metric("Status", s.status)
    breakdown = ", ".join(f"{n} {source}" for source, n in s.calls.items())
    calls.metric("Model calls", sum(s.calls.values()), help=breakdown or None)
    st.caption(f"Snapshot `{s.spec.snapshot}`, {s.spec.autonomy} autonomy")
    gauges = (
        ("cycles", len(s.cycles), b.max_cycles),
        ("strategies tried", s.strategies, b.max_strategies),
        ("holdout passes", s.holdout_passes, b.promote_target),
    )
    for column, (label, used, limit) in zip(st.columns(3), gauges, strict=True):
        column.progress(min(1.0, used / limit), text=f"{label}: {used} of {limit}")
    if s.stop:
        st.caption(f"Supervisor stopped the run: {s.stop}")


def round_view(ledger: Ledger, r: progress.Round) -> None:
    st.markdown(f"**Round {r.number}**")
    quant, gate, risk, arbiter = st.columns(4)
    q = r.quant["output"]
    a = r.assessment.payload if r.assessment is not None else None
    with quant:
        st.caption("Quant")
        model_written(r.quant["fallback"])
        st.write(f"{q['action']} · {q.get('family') or 'no family'}")
        st.write(q["thesis"])
        for response in q.get("responses", []):
            st.markdown(f"- answers `{response['code']}`: {response['response']}")
    with gate:
        st.caption("Compiler and Gatekeeper (code)")
        if r.attempt is not None:
            st.write(r.attempt.payload["description"])
            st.caption(f"key {r.attempt.payload['key']}")
        if a is not None:
            if a["gate"]["passed"]:
                st.success("gate passed")
            else:
                st.error("\n".join(f"- {reason}" for reason in a["gate"]["reasons"]))
    with risk:
        st.caption("Risk Manager")
        for o in a["objections"] if a else []:
            author = "model" if o["source"] == "judgement" else "auto"
            st.badge(f"{o['code']} · {o['severity']} · {author}", color=SEVERITY[o["severity"]])
            st.write(render(o["message"], ledger))
        if a is not None and not a["objections"]:
            st.write("no objections")
        if a is not None and a["veto"]:
            st.error("veto")
    with arbiter:
        st.caption("Arbiter (code)")
        if a is not None:
            st.write(f"**{a['decision']['action']}**: {a['decision']['reason']}")
        elif q["action"] == "decline":
            st.write("the Quant declined")
        else:
            st.write("judging…")


def debate_view(ledger: Ledger, s: progress.Summary) -> None:
    if (harvested := progress.brief(ledger, s.run)) is not None:
        fallback, lines = harvested
        with st.expander("Harvester brief"):
            model_written(fallback)
            st.markdown("\n".join(f"- {line}" for line in lines))
    cycles = progress.debate(ledger, s.run)
    if not cycles:
        st.info("No debate cycle has started yet.")
    for c in reversed(cycles):
        end = c.end
        title = f"Cycle {c.number}: " + (
            f"{end['family'] or 'no proposal'}, {end['outcome']}" if end else "in progress"
        )
        if end and end["holdout"]:
            title += f", holdout {end['holdout']}"
        with st.expander(title, expanded=c is cycles[-1]):
            for r in c.rounds:
                round_view(ledger, r)
            if end:
                st.caption(f"Lesson (code): {end['lesson']}")


def strategy_detail(ledger: Ledger, row: dict[str, Any]) -> None:
    result = ledger.event(row["backtest_seq"]).payload["result"]
    st.markdown(f"**Rule:** {row['rule']}")
    performance = pd.DataFrame(
        {"strategy": result["metrics"], "buy and hold": result["benchmark"]}
    ).rename(index=lambda name: name.replace("_", " "))
    left, right = st.columns([1, 2])
    left.dataframe(performance)
    trades, costs = result["trades"], result["cost_sensitivity"]
    left.caption(
        f"{trades['count']} trades, win rate {trades['win_rate']}, exposure {result['exposure']}, "
        f"Sharpe at 2x costs {costs['2x']}, at 3x {costs['3x']}"
    )
    curves = pd.DataFrame(progress.equity(result)).rename(columns={"buy_and_hold": "buy and hold"})
    right.line_chart(
        curves,
        x_label="trading day (development window)",
        y_label="growth of 1",
        color=["#e8833a", "#8a8f98"],
    )
    yearly = pd.DataFrame(result["yearly"]).set_index("year")["sharpe"]
    st.bar_chart(yearly, x_label="year of the development window", y_label="Sharpe", height=220)


def strategies_view(ledger: Ledger, s: progress.Summary) -> None:
    rows = progress.strategies(ledger, s.run)
    if not rows:
        st.info("No strategy has been judged yet.")
        return
    decisions = sorted({r["decision"] for r in rows})
    chosen = st.multiselect("Arbiter decision", decisions, default=decisions)
    reasons = sorted({x for r in rows for x in r["failed_checks"] + r["objections"]})
    wanted = set(st.multiselect("Failed check or objection", reasons))

    def matches(r: dict[str, Any]) -> bool:
        found = {*r["failed_checks"], *r["objections"]}
        return r["decision"] in chosen and (not wanted or bool(wanted & found))

    kept = [r for r in rows if matches(r)]
    shown = pd.DataFrame(kept, columns=list(rows[0])).drop(columns=["rule", "backtest_seq"])
    st.dataframe(shown, hide_index=True)
    if not kept:
        return
    labels = [f"cycle {r['cycle']}, round {r['round']}: {r['key']}" for r in kept]
    picked = st.selectbox("Strategy", range(len(kept)), format_func=labels.__getitem__)
    strategy_detail(ledger, kept[picked])


def memo_view(ledger: Ledger, s: progress.Summary) -> None:
    if output := st.session_state.pop("decision_output", None):
        st.code(output)
    if (v := s.verification) is not None:
        checked = f"{v['placeholders']} figures and {v['comparisons']} comparisons checked"
        if v["ok"]:
            st.success(f"Claim Verifier: {checked}, all bound to the ledger.")
        else:
            st.error("Verification failed:\n" + "\n".join(f"- {p}" for p in v["problems"]))
    if s.status == "awaiting approval":
        st.warning("This run is waiting for a human decision. Approval never runs the final exam.")
        note = st.text_input("Note recorded with the decision", key=f"note-{s.run}")
        approve, reject = st.columns(2)
        clicked = [
            approve.button("Approve", key="approve", type="primary") and "approve",
            reject.button("Reject", key="reject") and "reject",
        ]
        if decision := next((c for c in clicked if c), None):
            done = decide(s.run, decision, note)
            st.session_state["decision_output"] = done.stdout + done.stderr
            st.rerun()
    run_dir = HOME / "runs" / s.run
    memo = next((run_dir / n for n in ("memo.md", "memo.draft.md") if (run_dir / n).exists()), None)
    if memo is None:
        st.info("The memo is written once the run stops and its claims are verified.")
        return
    st.caption(
        f"{memo.name}. The summary, candidate notes, rejected hypotheses and risks are written by "
        "the Reporter model; code filled in and checked every figure in them."
    )
    st.markdown(memo.read_text())
    if (addendum := run_dir / "addendum.md").exists():
        st.divider()
        st.markdown(addendum.read_text())


def reliability_view(ledger: Ledger, s: progress.Summary) -> None:
    roles, fallbacks = progress.reliability(ledger, s.run)
    if not roles:
        st.info("No model calls yet.")
        return
    table = pd.DataFrame(roles).set_index("role")
    outcomes = {"first_try_valid": "valid first time", "repaired": "after repair"}
    outcomes |= {"fallbacks": "fallback"}
    st.bar_chart(
        table[list(outcomes)].rename(columns=outcomes),
        x_label="agent",
        y_label="outputs",
        color=["#4c9a6a", "#e0a43a", "#c8553d"],
        height=260,
    )
    st.dataframe(table)
    st.subheader("Fallbacks that fired")
    if fallbacks:
        st.dataframe(pd.DataFrame(fallbacks), hide_index=True)
    else:
        st.write("none")


def runs_view(ledger: Ledger) -> None:
    st.caption("Research runs and agent-free baselines on every snapshot, newest first.")
    st.dataframe(pd.DataFrame(progress.runs(ledger, HOME)[::-1]), hide_index=True)


PAGES = {
    "Debate": debate_view,
    "Strategies": strategies_view,
    "Memo": memo_view,
    "Reliability": reliability_view,
}


def page(run: str | None, view: str) -> None:
    with Ledger(LEDGER, readonly=True) as ledger:
        if view == "All runs" or run is None:
            runs_view(ledger)
            return
        s = progress.summary(ledger, HOME, run)
        if s is None:
            st.error(f"No run named {run!r}.")
            return
        header(s)
        PAGES[view](ledger, s)


def main() -> None:
    st.set_page_config(page_title="Recon", page_icon=":material/science:", layout="wide")
    st.title("Recon")
    if not LEDGER.exists():
        st.info(f"No ledger yet at {LEDGER}. Start a run with `recon run start`.")
        return
    with Ledger(LEDGER, readonly=True) as ledger:
        research = [r["run"] for r in progress.runs(ledger, HOME) if r["kind"] != "other"]
    with st.sidebar:
        view = st.radio("View", VIEWS, key="view")
        run = st.selectbox("Run", research[::-1], key="run") if research else None
        live = st.toggle("Live refresh", value=True, help=f"Re-read the ledger every {REFRESH_S}s")
        st.caption(f"Ledger {LEDGER}, opened read-only.")
    st.fragment(page, run_every=REFRESH_S if live else None)(run, view)


main()
