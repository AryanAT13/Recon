"""Read-only operator dashboard: it reads the ledger and memo files, never prices or the vault.

Approve and reject run the `recon run` command itself, so they behave exactly like the CLI.
"""

import html
import os
import subprocess
import sys
from typing import Any, Literal

import altair as alt
import pandas as pd
import streamlit as st

from recon.agents.refs import render
from recon.config import recon_home
from recon.dashboard import (
    AXIS,
    BENCHMARK,
    CRITICAL,
    GOOD,
    GRID,
    HAIRLINE,
    MONO,
    MUTED,
    NEGATIVE,
    POSITIVE,
    STRATEGY,
    SURFACE,
    WARNING,
)
from recon.judge.gatekeeper import GatePolicy
from recon.ledger import Ledger
from recon.orchestrator import progress

HOME = recon_home()
LEDGER = HOME / "ledger.db"
REFRESH_S = 5
POLICY = GatePolicy()
Color = Literal["gray", "orange", "red", "violet"]
SEVERITY: dict[str, Color] = {"low": "gray", "medium": "orange", "high": "red", "severe": "violet"}
VIEWS = ("Debate", "Strategies", "Trace", "Memo", "Reliability", "All runs")
CSS = f"""<style>
[data-testid="stMetricValue"] {{ font-family: {MONO}; font-variant-numeric: tabular-nums;
  font-size: 1.15rem; }}
[data-testid="stMetricLabel"] p {{ font-size: .68rem; letter-spacing: .09em;
  text-transform: uppercase; color: {MUTED}; }}
.rc-label {{ font-size: .68rem; letter-spacing: .09em; text-transform: uppercase; color: {MUTED};
  border-bottom: 1px solid {HAIRLINE}; padding-bottom: .2rem; margin: .2rem 0 .4rem; }}
.rc-title {{ font-family: {MONO}; font-size: .8rem; letter-spacing: .2em; color: {MUTED}; }}
.block-container {{ padding-top: 2.2rem; }}
</style>"""


def label(text: str) -> None:
    st.html(f'<div class="rc-label">{html.escape(text)}</div>')


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def model_written(fallback: bool = False) -> None:
    if fallback:
        st.badge("fallback (code)", color="gray")
    else:
        st.badge("model-written", color="blue")


def decide(run: str, decision: str, note: str) -> subprocess.CompletedProcess[str]:
    """Runs `recon run approve|reject`: the same command, and so the same code path, as the CLI."""
    command = [sys.executable, "-m", "recon", "run", decision, "--run", run, "--note", note]
    env = os.environ | {"RECON_HOME": str(HOME)}
    return subprocess.run(command, capture_output=True, text=True, env=env, timeout=300)


def show(chart: Any) -> None:
    styled = (
        chart.configure(background="transparent", font=MONO)
        .configure_axis(
            gridColor=GRID,
            domainColor=AXIS,
            tickColor=AXIS,
            labelColor=MUTED,
            titleColor=MUTED,
            labelFontSize=10,
            titleFontSize=10,
            titleFontWeight="normal",
        )
        .configure_view(strokeWidth=0)
        .configure_legend(labelColor=MUTED, orient="top", title=None, labelFontSize=10)
    )
    st.altair_chart(styled, use_container_width=True, theme=None)


def header(s: progress.Summary, t: progress.Telemetry) -> None:
    b = s.spec.budgets
    with st.container(border=True):
        cells = (
            ("status", s.status),
            ("cycles", f"{len(s.cycles)}/{b.max_cycles}"),
            ("strategies", f"{s.strategies}/{b.max_strategies}"),
            ("holdout pass", f"{s.holdout_passes}/{b.promote_target}"),
            ("calls live+replay", f"{s.calls['live']}+{s.calls['cassette']}"),
            ("tokens in/out", f"{t.tokens_in / 1000:.0f}k/{t.tokens_out / 1000:.0f}k"),
            ("mean latency", f"{t.mean_latency_s:.2f}s" if t.mean_latency_s else "-"),
            ("elapsed", f"{t.elapsed_s / 60:.1f}m"),
        )
        widths = [2, 1, 1, 1, 1, 1, 1, 1]
        for column, (name, value) in zip(st.columns(widths), cells, strict=True):
            column.metric(name, value)
        gauges = (
            ("cycles", len(s.cycles), b.max_cycles),
            ("strategies", s.strategies, b.max_strategies),
            ("holdout passes", s.holdout_passes, b.promote_target),
        )
        for column, (name, used, limit) in zip(st.columns(3), gauges, strict=True):
            column.progress(min(1.0, used / limit), text=f"{name} {used}/{limit}")
        facts = [f"snapshot {s.spec.snapshot}", f"{s.spec.autonomy} autonomy", t.last_event]
        facts += [f"repairs {t.repairs}", f"fallbacks {t.fallbacks}"]
        if s.stop:
            facts.append(f"stopped: {s.stop}")
        st.caption("  ·  ".join(facts))


def round_view(ledger: Ledger, r: progress.Round) -> None:
    q = r.quant["output"]
    a = r.assessment.payload if r.assessment is not None else None
    with st.container(border=True):
        quant, gate, risk, arbiter = st.columns([3, 3, 3, 2])
        with quant:
            label(f"round {r.number} · quant")
            model_written(r.quant["fallback"])
            st.write(f"`{q['action']}` · {q.get('family') or 'no family'}")
            st.write(q["thesis"])
            for response in q.get("responses", []):
                st.markdown(f"- answers `{response['code']}`: {response['response']}")
        with gate:
            label("compiler · gatekeeper")
            if r.attempt is not None:
                st.write(r.attempt.payload["description"])
                st.caption(f"key `{r.attempt.payload['key']}`")
            if a is not None:
                st.markdown(f"gate `{'PASS' if a['gate']['passed'] else 'FAIL'}`")
                for reason in a["gate"]["reasons"]:
                    st.caption(reason)
        with risk:
            label("risk manager")
            for o in a["objections"] if a else []:
                author = "model" if o["source"] == "judgement" else "auto"
                st.badge(f"{o['code']} · {o['severity']} · {author}", color=SEVERITY[o["severity"]])
                st.caption(render(o["message"], ledger))
            if a is not None and not a["objections"]:
                st.caption("no objections")
            if a is not None and a["veto"]:
                st.markdown("`VETO`")
        with arbiter:
            label("arbiter")
            if a is not None:
                st.markdown(f"`{a['decision']['action'].upper()}`")
                st.caption(a["decision"]["reason"])
            elif q["action"] == "decline":
                st.caption("the Quant declined")
            else:
                st.caption("judging…")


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
        title = f"cycle {c.number} · " + (
            f"{end['family'] or 'no proposal'} · {end['outcome']}" if end else "in progress"
        )
        if end and end["holdout"]:
            title += f" · holdout {end['holdout']}"
        with st.expander(title, expanded=c is cycles[-1]):
            for r in c.rounds:
                round_view(ledger, r)
            if end:
                st.caption(f"lesson (code): {end['lesson']}")


def equity_chart(result: dict[str, Any]) -> None:
    wealth = progress.equity(result)
    names = {"strategy": "strategy", "buy_and_hold": "buy and hold"}
    drawdowns = {key: progress.drawdown(curve) for key, curve in wealth.items()}
    days = range(len(wealth["strategy"]))
    long = pd.concat(
        pd.DataFrame(
            {"day": days, "series": name, "growth": wealth[key], "drawdown": drawdowns[key]}
        )
        for key, name in names.items()
    )
    wide = pd.DataFrame(
        {"day": days}
        | {f"growth {name}": wealth[key] for key, name in names.items()}
        | {f"drawdown {name}": drawdowns[key] for key, name in names.items()}
    )
    color = alt.Color(
        "series:N", scale=alt.Scale(domain=list(names.values()), range=[STRATEGY, BENCHMARK])
    )
    hover = alt.selection_point(nearest=True, on="pointerover", fields=["day"], empty=False)
    x = alt.X("day:Q", title="trading day, development window")
    tooltip = [alt.Tooltip(c, type="quantitative", format=".4f") for c in wide.columns[1:]]
    crosshair = (
        alt.Chart(wide)
        .mark_rule(color=MUTED, strokeWidth=1)
        .encode(
            x="day:Q",
            opacity=alt.condition(hover, alt.value(0.7), alt.value(0)),
            tooltip=[alt.Tooltip("day:Q"), *tooltip],
        )
        .add_params(hover)
    )
    growth = (
        alt.Chart(long)
        .mark_line(strokeWidth=2)
        .encode(
            x=x, y=alt.Y("growth:Q", title="growth of 1", scale=alt.Scale(zero=False)), color=color
        )
    )
    drawdown = (
        alt.Chart(long)
        .mark_line(strokeWidth=1.5)
        .encode(
            x=x, y=alt.Y("drawdown:Q", title="drawdown", axis=alt.Axis(format="%")), color=color
        )
    )
    show(
        alt.vconcat(
            (growth + crosshair).properties(height=210),
            (drawdown + crosshair).properties(height=100),
        ).resolve_scale(x="shared")
    )


def luck_chart(dsr: dict[str, Any], days: int) -> None:
    curve = pd.DataFrame(progress.luck_curve(days, dsr["n_trials"]), columns=["trials", "luck"])
    here = pd.DataFrame([{"trials": dsr["n_trials"], "sharpe": dsr["sharpe"]}])
    x = alt.X("trials:Q", title="distinct strategies tried on this snapshot")
    line = (
        alt.Chart(curve)
        .mark_line(strokeWidth=2, color=MUTED)
        .encode(
            x=x,
            y=alt.Y("luck:Q", title="annualized Sharpe"),
            tooltip=["trials", alt.Tooltip("luck:Q", format=".3f", title="luckiest expected")],
        )
    )
    point = (
        alt.Chart(here)
        .mark_point(filled=True, size=90, color=STRATEGY)
        .encode(x=x, y="sharpe:Q", tooltip=["trials", alt.Tooltip("sharpe:Q", format=".3f")])
    )
    marker = point.mark_text(align="left", dx=8, color=MUTED, fontSize=10).encode(
        text=alt.value("active-return Sharpe")
    )
    luck_text = (
        alt.Chart(curve.iloc[[-1]])
        .mark_text(align="right", dy=-8, color=MUTED, fontSize=10)
        .encode(x=x, y="luck:Q", text=alt.value("luckiest of n, no skill"))
    )
    show((line + point + marker + luck_text).properties(height=230))


def cost_chart(result: dict[str, Any]) -> None:
    costs = pd.DataFrame(
        [{"costs": k, "sharpe": v} for k, v in result["cost_sensitivity"].items() if v is not None]
    )
    bars = (
        alt.Chart(costs)
        .mark_bar(color=STRATEGY, size=28, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("costs:N", title="trading costs", sort=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("sharpe:Q", title="Sharpe"),
            tooltip=["costs", alt.Tooltip("sharpe:Q", format=".4f")],
        )
    )
    layers = bars + alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=AXIS).encode(y="y:Q")
    if (bench := result["benchmark"]["sharpe"]) is not None:
        ref = pd.DataFrame({"y": [bench], "label": ["buy and hold"]})
        rule = alt.Chart(ref).mark_rule(color=BENCHMARK, strokeDash=[4, 3]).encode(y="y:Q")
        text = rule.mark_text(align="left", dy=-6, x=4, color=MUTED, fontSize=10)
        layers = layers + rule + text.encode(text="label:N")
    show(layers.properties(height=200))


def yearly_chart(result: dict[str, Any]) -> None:
    years = pd.DataFrame(
        [
            {"year": y["year"], "sharpe": y["sharpe"], "return": y["return"]}
            | {"sign": "positive" if y["sharpe"] >= 0 else "negative"}
            for y in result["yearly"]
            if y["sharpe"] is not None
        ]
    )
    sign = alt.Scale(domain=["positive", "negative"], range=[POSITIVE, NEGATIVE])
    bars = (
        alt.Chart(years)
        .mark_bar(size=18, cornerRadius=2)
        .encode(
            x=alt.X("year:O", title="year of the development window", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("sharpe:Q", title="Sharpe"),
            color=alt.Color("sign:N", scale=sign),
            tooltip=[
                "year",
                alt.Tooltip("sharpe:Q", format=".3f"),
                alt.Tooltip("return:Q", format=".2%"),
            ],
        )
    )
    show(bars.properties(height=200))


def readout(assessment: dict[str, Any]) -> str:
    gate = assessment["gate"]
    at_least = {"enough_trades", "tolerable_drawdown", "positive_in_most_years"}
    rows = [f"{'STRUCTURAL CHECK':<23}{'VALUE':>9}{'BAR':>10}  RESULT"]
    for c in gate["checks"]:
        bar = ("≥" if c["name"] in at_least else ">") + fmt(c["threshold"], 2)
        verdict = "PASS" if c["passed"] else "FAIL"
        rows.append(f"{c['name']:<23}{fmt(c['value']):>9}{bar:>10}  {verdict}")
    dsr, rc = gate["deflated_sharpe"], gate["reality_check"]
    dsr_ok = dsr["probability"] >= POLICY.dsr_confidence
    rc_ok = rc["p_value"] <= POLICY.reality_check_alpha
    dsr_bar, rc_bar = f"≥{POLICY.dsr_confidence}", f"≤{POLICY.reality_check_alpha}"
    rows += [
        "",
        f"{'LUCK TEST':<23}{'STAT':>9}{'BAR':>10}  RESULT",
        f"{'deflated sharpe, P':<23}{fmt(dsr['probability']):>9}{dsr_bar:>10}  "
        f"{'PASS' if dsr_ok else 'FAIL'}",
        f"  sharpe {fmt(dsr['sharpe'], 3)}, luckiest of {dsr['n_trials']} "
        f"{fmt(dsr['luck_sharpe'], 3)}",
        f"{'reality check, p':<23}{fmt(rc['p_value']):>9}{rc_bar:>10}  "
        f"{'PASS' if rc_ok else 'FAIL'}",
        f"  t {fmt(rc['t_stat'], 3)}, {rc['trials']} trials, stationary bootstrap",
    ]
    return "\n".join(rows)


def trade_stats(result: dict[str, Any]) -> str:
    trades, concentration = result["trades"], result["concentration"]
    rows = (
        ("trades", trades["count"]),
        ("win rate", fmt(trades["win_rate"])),
        ("avg holding days", fmt(trades["avg_holding_days"], 1)),
        ("exposure", fmt(result["exposure"])),
        ("annual turnover", fmt(result["annual_turnover"], 2)),
        ("positive years", fmt(result["share_positive_years"], 2)),
        ("assets traded", concentration["assets_traded"]),
        ("top-3 gain share", fmt(concentration["top3_gain_share"], 3)),
    )
    return "\n".join(f"{name:<18}{value:>10}" for name, value in rows)


def strategy_detail(ledger: Ledger, row: dict[str, Any]) -> None:
    result = ledger.event(row["backtest_seq"]).payload["result"]
    assessment = ledger.event(row["assessment_seq"]).payload
    st.markdown(f"**Rule** · {row['rule']}")
    left, right = st.columns([4, 3])
    with left, st.container(border=True):
        label("equity and drawdown · strategy against buy and hold")
        equity_chart(result)
    with right:
        with st.container(border=True):
            label("gatekeeper readout")
            st.code(readout(assessment), language=None)
        with st.container(border=True):
            label("deflated sharpe · the luck bar rises with every trial")
            luck_chart(assessment["gate"]["deflated_sharpe"], result["days"])
    costs, years, stats = st.columns([2, 3, 2])
    with costs, st.container(border=True):
        label("cost sensitivity")
        cost_chart(result)
    with years, st.container(border=True):
        label("sharpe by year")
        yearly_chart(result)
    with stats, st.container(border=True):
        label("trade statistics")
        st.code(trade_stats(result), language=None)


def strategies_view(ledger: Ledger, s: progress.Summary) -> None:
    rows = progress.strategies(ledger, s.run)
    if not rows:
        st.info("No strategy has been judged yet.")
        return
    decisions = sorted({r["decision"] for r in rows})
    left, right = st.columns(2)
    chosen = left.multiselect("Arbiter decision", decisions, default=decisions)
    reasons = sorted({x for r in rows for x in r["failed_checks"] + r["objections"]})
    wanted = set(right.multiselect("Failed check or objection", reasons))

    def matches(r: dict[str, Any]) -> bool:
        found = {*r["failed_checks"], *r["objections"]}
        return r["decision"] in chosen and (not wanted or bool(wanted & found))

    kept = [r for r in rows if matches(r)]
    hidden = ["rule", "backtest_seq", "assessment_seq"]
    numbers = {n: st.column_config.NumberColumn(format="%.4f") for n in ("sharpe", "buy_and_hold")}
    numbers["max_drawdown"] = st.column_config.NumberColumn(format="%.4f")
    table = pd.DataFrame(kept, columns=list(rows[0])).drop(columns=hidden)
    st.dataframe(table, hide_index=True, column_config=numbers)
    if not kept:
        return
    labels = [f"c{r['cycle']} r{r['round']} · {r['key']} · {r['decision']}" for r in kept]
    picked = st.selectbox("Strategy", range(len(kept)), format_func=labels.__getitem__)
    strategy_detail(ledger, kept[picked])


def trace_view(ledger: Ledger, s: progress.Summary) -> None:
    left, right = st.columns([3, 1])
    needle = left.text_input("Filter", placeholder="e.g. JUDGE, HOLDOUT, c2/r1, quant")
    calls = right.toggle("Show model calls", value=False)
    lines = [
        line
        for line in progress.trace(ledger, s.run)
        if (calls or "  MODEL  " not in line) and needle.lower() in line.lower()
    ]
    st.caption(f"{len(lines)} events · seq · time (UTC) · decision")
    st.code("\n".join(lines) or "no events", language=None, height=620)


def memo_view(ledger: Ledger, s: progress.Summary) -> None:
    if output := st.session_state.pop("decision_output", None):
        st.code(output, language=None)
    if (v := s.verification) is not None:
        checked = f"{v['placeholders']} figures, {v['comparisons']} comparisons"
        if v["ok"]:
            st.success(f"Claim Verifier: {checked} checked, all bound to the ledger.")
        else:
            st.error("Verification failed:\n" + "\n".join(f"- {p}" for p in v["problems"]))
    if s.status == "awaiting approval":
        with st.container(border=True):
            st.warning("This run waits for a human decision. Approval never runs the final exam.")
            note = st.text_input("Note recorded with the decision", key=f"note-{s.run}")
            approve, reject, _ = st.columns([1, 1, 4])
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
        f"{memo.name} · summary, candidate notes, rejected hypotheses and risks are written by "
        "the Reporter model; code filled in and checked every figure in them"
    )
    with st.container(border=True):
        st.markdown(memo.read_text())
    if (addendum := run_dir / "addendum.md").exists():
        with st.container(border=True):
            st.markdown(addendum.read_text())


def reliability_view(ledger: Ledger, s: progress.Summary) -> None:
    roles, fallbacks = progress.reliability(ledger, s.run)
    if not roles:
        st.info("No model calls yet.")
        return
    outcomes = {"first_try_valid": "valid first time", "repaired": "after repair"}
    outcomes |= {"fallbacks": "fallback"}
    stacked = pd.DataFrame(roles).melt(
        id_vars="role", value_vars=list(outcomes), var_name="outcome", value_name="count"
    )
    stacked["outcome"] = stacked["outcome"].map(outcomes)
    calls = pd.DataFrame(
        [
            {
                "call": i,
                "role": e.payload["role"],
                "latency_s": e.payload["latency_s"],
                "attempt": e.payload["attempt"],
                "reply": "accepted" if e.payload["valid"] else "rejected",
            }
            for i, e in enumerate(ledger.events(s.run, "model_call"), start=1)
        ]
    )
    status = alt.Scale(domain=list(outcomes.values()), range=[GOOD, WARNING, CRITICAL])
    left, right = st.columns(2)
    with left, st.container(border=True):
        label("agent outputs by outcome")
        show(
            alt.Chart(stacked)
            .mark_bar(size=22, stroke=SURFACE, strokeWidth=2)
            .encode(
                y=alt.Y("role:N", title=None),
                x=alt.X("count:Q", title="outputs"),
                color=alt.Color("outcome:N", scale=status),
                tooltip=["role", "outcome", "count"],
            )
            .properties(height=200)
        )
    with right, st.container(border=True):
        label("latency per model call · cross = rejected reply")
        if not calls.empty:
            shapes = alt.Scale(domain=["accepted", "rejected"], range=["circle", "cross"])
            show(
                alt.Chart(calls)
                .mark_point(size=60, color=STRATEGY, filled=True)
                .encode(
                    x=alt.X("call:Q", title="call, in order"),
                    y=alt.Y("latency_s:Q", title="seconds"),
                    shape=alt.Shape("reply:N", scale=shapes),
                    tooltip=["call", "role", "attempt", "reply", "latency_s"],
                )
                .properties(height=200)
            )
    st.dataframe(pd.DataFrame(roles).set_index("role"))
    label("fallbacks that fired")
    if fallbacks:
        st.dataframe(pd.DataFrame(fallbacks), hide_index=True)
    else:
        st.caption("none")


def runs_view(ledger: Ledger) -> None:
    label("research runs and agent-free baselines, newest first")
    st.dataframe(pd.DataFrame(progress.runs(ledger, HOME)[::-1]), hide_index=True)


PAGES = {
    "Debate": debate_view,
    "Strategies": strategies_view,
    "Trace": trace_view,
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
        header(s, progress.telemetry(ledger, run))
        PAGES[view](ledger, s)


def main() -> None:
    st.set_page_config(page_title="Recon", layout="wide")
    st.html(CSS)
    st.html('<div class="rc-title">RECON · RESEARCH TERMINAL · READ-ONLY</div>')
    if not LEDGER.exists():
        st.info(f"No ledger yet at {LEDGER}. Start a run with `recon run start`.")
        return
    with Ledger(LEDGER, readonly=True) as ledger:
        research = [r["run"] for r in progress.runs(ledger, HOME) if r["kind"] != "other"]
    with st.sidebar:
        view = st.radio("View", VIEWS, key="view")
        run = st.selectbox("Run", research[::-1], key="run") if research else None
        live = st.toggle("Live refresh", value=True, help=f"Re-read the ledger every {REFRESH_S}s")
        st.caption(f"ledger {LEDGER} · read-only")
    st.fragment(page, run_every=REFRESH_S if live else None)(run, view)


main()
