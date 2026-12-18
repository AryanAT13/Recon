"""Read-only operator dashboard: it reads the ledger and memo files, never prices or the vault.

Approve and reject run the `recon run` command itself, so they behave exactly like the CLI.
"""

import html
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from recon import dashboard as palette
from recon.agents.refs import render
from recon.config import recon_home
from recon.dashboard import charts, figures
from recon.experiments.report import Result, collect, pooled, wilson
from recon.experiments.spec import load_experiment
from recon.judge.gatekeeper import GatePolicy
from recon.ledger import Ledger
from recon.orchestrator import progress

HERE = Path(__file__).parent
HOME = recon_home()
EXPERIMENTS = Path("configs/experiments")
REFRESH_S = 5
POLICY = GatePolicy()
SEVERITY = {"low": 1, "medium": 2, "high": 3, "severe": 4}
SYMBOLS = {"gt": ">", "lt": "<", "crosses_above": "crosses above", "crosses_below": "crosses below"}
STATES = {"running": "running", "awaiting approval": "waiting", "paused": "waiting"}
STATES |= {"interrupted": "failed", "inconsistent": "failed", "halted": "failed"}
VARIABLES = {
    "page": palette.PAGE,
    "line": palette.HAIRLINE,
    "ink": palette.INK,
    "muted": palette.MUTED,
    "faint": palette.FAINT,
    "model": palette.MODEL,
    "code": palette.CODE,
    "fail": palette.FAIL,
    "model-text": palette.MODEL_TEXT,
    "code-text": palette.CODE_TEXT,
    "mono": palette.MONO,
    "serif": palette.SERIF,
}
FIGURE = st.components.v2.component(
    "recon_figure",
    html='<div class="figure"></div><div class="note" hidden></div>',
    css=".figure svg{display:block;width:100%;height:auto}.note{position:fixed;z-index:999;"
    f"max-width:560px;padding:6px 9px;font:11.5px {palette.MONO};color:{palette.INK};"
    f"background:{palette.PAGE};border:1px solid {palette.FAINT};pointer-events:none}}",
    js=(HERE / "figure.js").read_text(),
)
esc = html.escape


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def panel(title: str, note: str = "") -> None:
    st.html(f'<div class="panel"><h2>{esc(title)}</h2><p>{esc(note)}</p></div>')


def plain(text: str) -> None:
    st.html(f'<p class="plain">{esc(text)}</p>')


def draw(svg: str, key: str) -> None:
    """Shows a figure; clicking a strategy in it selects that strategy."""
    if picked := FIGURE(data=svg, key=key, on_picked_change=lambda: None).picked:
        st.session_state["strategy"] = picked


def chart(made: Any) -> None:
    st.altair_chart(made, width="stretch", theme=None)


def written(fallback: bool) -> str:
    """Says whether a model or its deterministic fallback produced the text that follows."""
    return (
        '<span class="by">fallback (code)</span>'
        if fallback
        else '<span class="by written">model-written</span>'
    )


def decide(home: Path, run: str, decision: str, note: str) -> subprocess.CompletedProcess[str]:
    """Runs `recon run approve|reject`: the same command, and so the same code path, as the CLI."""
    command = [sys.executable, "-m", "recon", "run", decision, "--run", run, "--note", note]
    env = os.environ | {"RECON_HOME": str(home)}
    return subprocess.run(command, capture_output=True, text=True, env=env, timeout=300)


# ---- telemetry rail --------------------------------------------------------------------------


def rail(ledger: Ledger, s: progress.Summary) -> None:
    t, b = progress.telemetry(ledger, s.run), s.spec.budgets
    budgets = (
        ("cycles", len(s.cycles), b.max_cycles),
        ("strategies", s.strategies, b.max_strategies),
        ("holdout passes", s.holdout_passes, b.promote_target),
    )
    cells = [f'<b class="state {STATES.get(s.status, "ended")}">{esc(s.status)}</b>']
    cells[0] += f"<span>{esc(s.run)}</span>"
    for name, used, limit in budgets:
        share = min(100, round(100 * used / limit))
        cells.append(
            f"<b>{used}<small>/{limit}</small></b><span>{name}</span>"
            f'<div class="spent"><i style="width:{share}%"></i></div>'
        )
    latency = f"{t.mean_latency_s:.2f}s" if t.mean_latency_s else "-"
    elapsed = f"{t.elapsed_s / 60:.1f}m" if t.elapsed_s >= 60 else f"{t.elapsed_s:.0f}s"
    tokens = f"{t.tokens_in / 1000:.0f}k<small> / {t.tokens_out / 1000:.0f}k</small>"
    cells += [
        f"<b>{s.calls['live']}<small> + {s.calls['cassette']}</small></b>"
        "<span>calls live + replayed</span>",
        f"<b>{tokens}</b><span>tokens in / out</span>",
        f"<b>{latency}</b><span>mean latency</span>",
        f"<b>{elapsed}</b><span>elapsed</span>",
    ]
    track = []
    for name, state in progress.stages(ledger, s.run):
        shown = f"{name} {len(s.cycles)}/{b.max_cycles}" if name == "cycle" else name
        track.append(f'<span class="{state}">{shown}</span>')
    facts = [s.spec.snapshot, f"{s.spec.autonomy} autonomy", f"last event {t.last_event}"]
    facts += [f"{t.repairs} repairs", f"{t.fallbacks} fallbacks"]
    facts += [f"stopped: {s.stop}"] if s.stop else []
    st.html(
        f'<div class="rail">{"".join(f"<div>{c}</div>" for c in cells)}</div>'
        f'<div class="stages" style="padding-top:.7rem">{"<em>→</em>".join(track)}'
        f"<p>{esc('  ·  '.join(facts))}</p></div>"
    )


# ---- operations ------------------------------------------------------------------------------


def judged(ledger: Ledger, run: str) -> list[dict[str, Any]]:
    """Every judged strategy with its step name and its margin on every gate check."""
    rows = progress.strategies(ledger, run)
    for row in rows:
        gate = ledger.event(row["assessment_seq"]).payload["gate"]
        row["step"] = f"c{row['cycle']}/r{row['round']}"
        row["margins"] = figures.margins(gate, POLICY.dsr_confidence, POLICY.reality_check_alpha)
    return rows


def chosen_step(rows: list[dict[str, Any]]) -> str | None:
    """The strategy picked anywhere in the dashboard, else an approved one, else the best Sharpe."""
    steps = {r["step"]: (r["decision"] == "approve", r["sharpe"] or -9.0) for r in rows}
    picked = st.session_state.get("strategy")
    return picked if picked in steps else max(steps, key=steps.__getitem__, default=None)


def log(lines: list[str], cls: str = "") -> None:
    """Trace lines, coloured by who acted: amber for a model, white for a human, steel for code."""
    shown = []
    for line in lines:
        kind = line[18:30].strip()
        who = "m" if kind in ("AGENT", "MODEL") else "h" if kind in ("GATE", "START", "END") else ""
        rest, _, outcome = line[30:].partition(" -> ")
        tone = "g" if outcome.startswith("APPROVE") else "x" if outcome.startswith("END") else ""
        tail = f' → <span class="{tone}">{esc(outcome)}</span>' if outcome else ""
        shown.append(
            f'<div class="{who}">{esc(line[:18])}<b>{esc(line[18:30])}</b>{esc(rest)}{tail}</div>'
        )
    st.html(f'<div class="log {cls}">{"".join(shown) or "no events"}</div>')


def operations_view(ledger: Ledger, s: progress.Summary, home: Path) -> None:
    events = list(ledger.events(s.run))
    rows, verdicts = judged(ledger, s.run), progress.search(ledger, s.run)
    left, right = st.columns([5, 7], gap="medium")
    with left:
        panel("Provenance", "each tick is a ledger event; each chord links a step to what it used")
        centre = (str(len(events)), "events on the chain", f"head {events[-1].hash[:8]}")
        draw(figures.provenance_ring(events, progress.links(ledger, s.run), centre), "ring")
    with right:
        panel("Gauntlet", "one thread per strategy; below the dashed bar it fails that check")
        step = chosen_step(rows)
        draw(figures.gauntlet(rows, step), "gauntlet")
        bar, tail = st.columns([1, 1], gap="medium")
        with bar:
            panel("Search discipline", "the bar rises with every strategy tried")
            most = max((v["trials"] for v in verdicts), default=1)
            days = verdicts[0]["days"] if verdicts else 1
            draw(figures.luck_bar(verdicts, progress.luck_curve(days, most), step), "luck")
        with tail:
            panel("Decision trace", "latest first")
            quiet = [x for x in progress.trace(ledger, s.run) if "  MODEL  " not in x]
            log([x[:30] + " ".join(x[30:].split()) for x in quiet[:-14:-1]], "tail")
    panel("Flight recorder", "who was working when; hollow bars are replies the checks rejected")
    draw(figures.timeline(events), "timeline")


# ---- debate ----------------------------------------------------------------------------------


def severity(level: str) -> str:
    n = SEVERITY[level]
    return f'<span class="sev" title="{level}">{"▮" * n}<i>{"▮" * (4 - n)}</i></span>'


def round_html(ledger: Ledger, r: progress.Round) -> str:
    q = r.quant["output"]
    a = r.assessment.payload if r.assessment is not None else None
    quant = (
        f"<h3>Round {r.number} · Quant</h3>{written(r.quant['fallback'])}"
        f'<p class="code">{esc(q["action"])} {esc(q.get("family") or "")}</p>'
        f'<p class="model">{esc(q["thesis"])}</p>'
    )
    answers = ""
    if given := q.get("responses", []):
        items = "".join(
            f'<dt>answers {esc(x["code"])}</dt><dd class="model">{esc(x["response"])}</dd>'
            for x in given
        )
        answers = f"<dl>{items}</dl>"
    if q["action"] == "decline":
        stop = '<h3>Arbiter</h3><p class="code">the Quant declined</p>'
        lanes = "".join(f"<section>{lane}</section>" for lane in (quant, answers, stop))
        return f'<div class="round declined">{lanes}</div>'
    gate = "<h3>Compiler · Gatekeeper</h3>"
    if r.attempt is not None:
        about = r.attempt.payload
        gate += f'<p class="code">{esc(about["description"])}</p>'
        gate += f'<span class="by">key {about["key"]}</span>'
    if a is not None:
        passed = a["gate"]["passed"]
        tone = "good" if passed else "bad"
        reasons = "".join(f'<li class="bad">{esc(x)}</li>' for x in a["gate"]["reasons"])
        gate += f'<p class="verdict {tone}">gate {"PASS" if passed else "FAIL"}</p>'
        gate += f'<ul class="checks">{reasons or "<li>every check cleared</li>"}</ul>'
    risk, arbiter = "<h3>Risk Manager</h3>", "<h3>Arbiter</h3>"
    if a is not None:
        for o in a["objections"]:
            model = o["source"] == "judgement"
            who = (
                '<span class="by written">model</span>' if model else '<span class="by">auto</span>'
            )
            message = esc(render(o["message"], ledger))
            risk += f"<dl><dt>{severity(o['severity'])}{esc(o['code'])} · {o['severity']}</dt>"
            risk += f'<dd>{who}</dd><dd class="{"model" if model else "code"}">{message}</dd></dl>'
        if not a["objections"]:
            risk += '<p class="code">no objections</p>'
        if a["veto"]:
            risk += '<p class="verdict bad">VETO</p>'
        action = a["decision"]["action"]
        tone = {"approve": "good", "end": "bad"}.get(action, "")
        arbiter += f'<p class="verdict {tone}">{action.upper()}</p>'
        arbiter += f'<p class="code">{esc(a["decision"]["reason"])}</p>'
    else:
        arbiter += '<p class="code">judging…</p>'
    lanes = "".join(f"<section>{lane}</section>" for lane in (quant + answers, gate, risk, arbiter))
    return f'<div class="round">{lanes}</div>'


def debate_view(ledger: Ledger, s: progress.Summary, home: Path) -> None:
    if (harvested := progress.brief(ledger, s.run)) is not None:
        fallback, lines = harvested
        with st.expander("Harvester brief"):
            text = "".join(f'<p class="model">{esc(line)}</p>' for line in lines)
            st.html(written(fallback) + text)
    cycles = progress.debate(ledger, s.run)
    if not cycles:
        plain("No debate cycle has started yet.")
    for c in reversed(cycles):
        end = c.end
        title = f"cycle {c.number} · " + (
            f"{end['family'] or 'no proposal'} · {end['outcome']}" if end else "in progress"
        )
        if end and end["holdout"]:
            title += f" · holdout {end['holdout']}"
        tried = sum(r.attempt is not None for r in c.rounds)
        title += f" · {tried} {'strategy' if tried == 1 else 'strategies'}"
        with st.expander(title, expanded=c is cycles[-1]):
            st.html("".join(round_html(ledger, r) for r in c.rounds))
            if end:
                plain(f"lesson (code): {end['lesson']}")


# ---- strategies ------------------------------------------------------------------------------


def formula(node: Any) -> str:
    """A rule's condition tree as one line of notation."""
    if not isinstance(node, dict):
        return f"{node:g}"
    if "ind" in node:
        return node["ind"] + (f"({node['window']})" if node.get("window") else "")
    if node["op"] == "not":
        return f"not ({formula(node['arg'])})"
    if "args" in node:
        parts = (f"({formula(a)})" if "args" in a else formula(a) for a in node["args"])
        return f" {node['op']} ".join(parts)
    return f"{formula(node['left'])} {SYMBOLS[node['op']]} {formula(node['right'])}"


def rule_table(strategy: dict[str, Any]) -> str:
    basket = strategy["basket"]
    rows = [("enter", formula(strategy["entry"]))]
    rows += [("exit", formula(strategy["exit"]))] if strategy.get("exit") else []
    limits = {"stop_loss": "stop loss", "atr_stop": "ATR stop", "max_holding_days": "max days"}
    rows += [(name, f"{strategy[k]:g}") for k, name in limits.items() if strategy.get(k)]
    rows += [("basket", basket if basket == "all" else ", ".join(basket))]
    rows += [("size", f"{strategy['position_size']:.0%} of each slot")]
    cells = "".join(f"<tr><th>{k}</th><td>{esc(v)}</td></tr>" for k, v in rows)
    return f'<table class="readout">{cells}</table>'


def readout(assessment: dict[str, Any], margins: dict[str, tuple[float, str]]) -> str:
    """Every gate check: value, bar, signed margin around the bar, and the verdict."""
    gate = assessment["gate"]
    dsr, rc = gate["deflated_sharpe"], gate["reality_check"]
    at_least = {"enough_trades", "tolerable_drawdown", "positive_in_most_years"}
    rows = [
        (c["name"], c["value"], "≥" if c["name"] in at_least else ">", c["threshold"], c["passed"])
        for c in gate["checks"]
    ]
    p, p_bar = dsr["probability"], POLICY.dsr_confidence
    q, q_bar = rc["p_value"], POLICY.reality_check_alpha
    rows += [("deflated_sharpe", p, "≥", p_bar, p >= p_bar)]
    rows += [("reality_check", q, "≤", q_bar, q <= q_bar)]
    labels = {"deflated_sharpe": "deflated sharpe, P", "reality_check": "reality check, p"}
    cells = ""
    for name, value, sign, bar, ok in rows:
        margin = margins[name][0]
        width = max(abs(margin) * 48, 1)
        tone, side = "good" if ok else "bad", 50 if margin >= 0 else 50 - width
        mark = f'<i class="{tone}" style="left:{side:.1f}%;width:{width:.1f}%"></i>'
        cells += (
            f'<tr><th>{labels.get(name, name)}</th><td class="n">{fmt(value)}</td>'
            f'<td class="n">{sign} {fmt(bar, 2)}</td><td class="gap">{mark}</td>'
            f'<td class="{tone}">{"PASS" if ok else "FAIL"}</td></tr>'
        )
    names = '<th>check</th><th class="n">value</th><th class="n">bar</th><th>margin</th><th></th>'
    return f'<table class="readout"><tr>{names}</tr>{cells}</table>'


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
        ("annual return", fmt(result["metrics"]["ann_return"])),
        ("annual volatility", fmt(result["metrics"]["ann_vol"])),
    )
    cells = "".join(f'<tr><th>{k}</th><td class="n">{v}</td></tr>' for k, v in rows)
    return f'<table class="readout">{cells}</table>'


@st.cache_data(max_entries=200, show_spinner=False)
def null_figure(ledger_path: str, seq: int, head: str) -> str:
    with Ledger(Path(ledger_path), readonly=True) as ledger:
        check = ledger.event(seq).payload["gate"]["reality_check"]
        return figures.null_histogram(progress.reality_null(ledger, seq), check)


def strategy_detail(ledger: Ledger, row: dict[str, Any], home: Path) -> None:
    result = ledger.event(row["backtest_seq"]).payload["result"]
    event = ledger.event(row["assessment_seq"])
    attempt = ledger.find(f"{event.run_id}/{row['step']}/attempt")
    verdict = next(v for v in progress.search(ledger, event.run_id) if v["step"] == row["step"])
    assert attempt is not None
    left, right = st.columns([7, 5], gap="medium")
    with left:
        panel("Equity and drawdown", "development window, against holding the same basket")
        draw(figures.equity_curve(result), "equity")
    with right:
        panel("Rule", f"key {row['key']}")
        st.html(f'<p class="code">{esc(row["rule"])}</p>{rule_table(attempt.payload["strategy"])}')
        panel("Gatekeeper", "margin is measured from each check's bar")
        st.html(readout(event.payload, row["margins"]))
    deflated, reality = st.columns(2, gap="medium")
    with deflated:
        trials = verdict["trials"]
        panel("Deflated Sharpe", f"shaded: the chance it beats the luckiest of {trials} trials")
        draw(figures.sharpe_density(verdict), "density")
    with reality:
        panel("Reality check", "rose: resamples where luck alone did at least as well")
        draw(null_figure(str(home / "ledger.db"), event.seq, event.hash), "null")
    cost, years, stats = st.columns([4, 5, 3], gap="medium")
    with cost:
        hold = fmt(result["benchmark"]["sharpe"], 2)
        panel("Cost sensitivity", f"dashed: buy and hold, {hold}")
        chart(charts.costs(result))
    with years:
        panel("Sharpe by year")
        chart(charts.yearly(result))
    with stats:
        panel("Trade statistics")
        st.html(trade_stats(result))


def strategies_view(ledger: Ledger, s: progress.Summary, home: Path) -> None:
    rows = judged(ledger, s.run)
    if not rows:
        plain("No strategy has been judged yet.")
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
    panel("Gauntlet", "click a thread to open that strategy")
    draw(figures.gauntlet(kept, chosen_step(kept), width=1360), "gauntlet-wide")
    hidden = ["rule", "backtest_seq", "assessment_seq", "step", "margins"]
    numbers = {n: st.column_config.NumberColumn(format="%.4f") for n in ("sharpe", "buy_and_hold")}
    numbers["max_drawdown"] = st.column_config.NumberColumn(format="%.4f")
    table = pd.DataFrame(kept, columns=list(rows[0])).drop(columns=hidden)
    st.dataframe(table, hide_index=True, column_config=numbers)
    if not kept:
        return
    by_step = {r["step"]: r for r in kept}
    st.session_state["strategy"] = chosen_step(kept)
    picked = st.selectbox(
        "Strategy",
        list(by_step),
        key="strategy",
        format_func=lambda k: f"{k} · {by_step[k]['key']} · {by_step[k]['decision']}",
    )
    strategy_detail(ledger, by_step[picked], home)


# ---- trace, memo, reliability ----------------------------------------------------------------


def trace_view(ledger: Ledger, s: progress.Summary, home: Path) -> None:
    left, middle, right = st.columns([6, 2, 2], vertical_alignment="bottom")
    needle = left.text_input("Filter", placeholder="e.g. JUDGE, HOLDOUT, c2/r1, quant")
    calls = middle.toggle("Show model calls", value=False)
    lines = [
        line
        for line in progress.trace(ledger, s.run)
        if (calls or "  MODEL  " not in line) and needle.lower() in line.lower()
    ]
    right.download_button("Save as text", "\n".join(lines), f"{s.run}-trace.txt", on_click="ignore")
    panel(
        "Trace", f"{len(lines)} events: ledger sequence, UTC time, who acted and what was decided"
    )
    log(lines, "tall")


def memo_view(ledger: Ledger, s: progress.Summary, home: Path) -> None:
    if output := st.session_state.get(f"decision-{s.run}"):
        st.code(output, language=None)
    if (v := s.verification) is not None:
        checked = f"{v['placeholders']} figures, {v['comparisons']} comparisons"
        if v["ok"]:
            panel("Claim Verifier: passed", f"{checked} checked, all bound to the ledger")
        else:
            panel("Claim Verifier: FAILED", checked)
            problems = "".join(f'<li class="bad">{esc(p)}</li>' for p in v["problems"])
            st.html(f'<ul class="checks">{problems}</ul>')
    if s.status == "awaiting approval":
        panel("Your decision", "this run waits for a human; approval never runs the final exam")
        note = st.text_input("Note recorded with the decision", key=f"note-{s.run}")
        approve, reject, _ = st.columns([1, 1, 6])
        clicked = [
            approve.button("Approve", key="approve", type="primary") and "approve",
            reject.button("Reject", key="reject") and "reject",
        ]
        if decision := next((c for c in clicked if c), None):
            done = decide(home, s.run, decision, note)
            st.session_state[f"decision-{s.run}"] = done.stdout + done.stderr
            st.rerun()
    run_dir = home / "runs" / s.run
    memo = next((run_dir / n for n in ("memo.md", "memo.draft.md") if (run_dir / n).exists()), None)
    if memo is None:
        plain("The memo is written once the run stops and its claims are verified.")
        return
    panel(
        memo.name,
        "summary, candidate notes, rejected hypotheses and risks are written by the Reporter "
        "model; code filled in and checked every figure in them",
    )
    paper, evidence = st.columns([6, 5], gap="large")
    with paper, st.container(key="memo"):
        st.markdown(memo.read_text())
        if (addendum := run_dir / "addendum.md").exists():
            st.markdown(addendum.read_text())
    with evidence:
        claims = progress.claims(ledger, s.run)
        panel("Figures the models cited", f"{len(claims)} references, each filled in by code")
        names = "<th>event</th><th>written by</th><th>reference</th><th class='n'>value</th>"
        cells = "".join(
            f"<tr><td>#{seq}</td><td>{role}</td><td>{esc(body)}</td><td class='n'>{value}</td></tr>"
            for seq, role, body, value in claims
        )
        table = f'<table class="readout"><tr>{names}</tr>{cells}</table>'
        st.html(f'<div class="log tall">{table}</div>')


def reliability_view(ledger: Ledger, s: progress.Summary, home: Path) -> None:
    roles, fallbacks = progress.reliability(ledger, s.run)
    if not roles:
        plain("No model calls yet.")
        return
    calls = [
        {
            "call": i,
            "role": e.payload["role"],
            "latency_s": e.payload["latency_s"],
            "attempt": e.payload["attempt"],
            "reply": "accepted" if e.payload["valid"] else "rejected",
        }
        for i, e in enumerate(ledger.events(s.run, "model_call"), start=1)
    ]
    left, right = st.columns(2, gap="medium")
    with left:
        panel("Agent outputs", "whose answer was used: the model's, or the code fallback's")
        chart(charts.outcomes(roles))
    with right:
        panel("Latency per model call", "a cross is a reply that failed its checks")
        if calls:
            chart(charts.latency(calls))
    st.dataframe(pd.DataFrame(roles).set_index("role"))
    panel("Fallbacks that fired")
    if fallbacks:
        st.dataframe(pd.DataFrame(fallbacks), hide_index=True)
    else:
        plain("none")


# ---- benchmarks and runs ---------------------------------------------------------------------


@st.cache_data(ttl=30, show_spinner=False)
def benchmark_results(home: str) -> list[tuple[str, Result]]:
    """Every benchmark run on disk, read from its own ledger."""
    found = []
    for path in sorted(EXPERIMENTS.glob("*.yaml")):
        spec = load_experiment(path)
        found += [(spec.name, r) for r in collect(Path(home), spec) if r.status != "not run"]
    return found


def benchmarks_view(home: Path) -> None:
    results = benchmark_results(str(home))
    if not results:
        plain(f"No benchmark runs under {home / 'experiments'}; see `recon experiment run`.")
        return
    left, right = st.columns(2, gap="medium")
    rows = [
        (w, n, k, runs, wilson(k, runs))
        for w, n, k, runs in pooled([r for _, r in results])
        if runs
    ]
    names = list(dict.fromkeys(r[1] for r in rows))
    inks = dict(zip(names, (palette.INK, palette.CODE, palette.FAIL, palette.FAINT), strict=False))
    with left:
        panel("Signal against luck", "share of runs that accept something, with 95% intervals")
        draw(figures.forest(rows, inks), "forest")
    with right:
        panel("Every benchmark run", "one mark per run; hover for its counts")
        marks = [
            {
                "experiment": name,
                "arm": r.arm,
                "beta": r.world.beta,
                "seed": r.world.seed,
                "run": r.run,
                "tried": r.tried,
                "approved": r.approved,
                "holdout_passes": r.holdout_passes,
            }
            for name, r in results
        ]
        draw(figures.run_matrix(marks), "matrix")
    table = [{"experiment": name} | vars(r) | {"world": r.world.kind} for name, r in results]
    st.dataframe(pd.DataFrame(table).drop(columns=["replay"]), hide_index=True)


def runs_view(ledger: Ledger, home: Path) -> None:
    panel("All runs", "research runs and agent-free baselines in this ledger, newest first")
    st.dataframe(pd.DataFrame(progress.runs(ledger, home)[::-1]), hide_index=True)


# ---- shell -----------------------------------------------------------------------------------

PAGES: dict[str, Callable[[Ledger, progress.Summary, Path], None]] = {
    "Operations": operations_view,
    "Debate": debate_view,
    "Strategies": strategies_view,
    "Trace": trace_view,
    "Memo": memo_view,
    "Reliability": reliability_view,
}
VIEWS = (*PAGES, "Benchmarks", "All runs")


def page(choice: tuple[Path, str] | None, view: str) -> None:
    if view == "Benchmarks":
        benchmarks_view(HOME)
        return
    home, run = choice or (HOME, None)
    with Ledger(home / "ledger.db", readonly=True) as ledger:
        if view == "All runs" or run is None:
            runs_view(ledger, home)
            return
        s = progress.summary(ledger, home, run)
        if s is None:
            st.error(f"No run named {run!r}.")
            return
        rail(ledger, s)
        PAGES[view](ledger, s, home)


def run_choices() -> list[tuple[Path, str]]:
    """This home's research runs, newest first, then every benchmark run under it."""
    with Ledger(HOME / "ledger.db", readonly=True) as ledger:
        own = [r["run"] for r in progress.runs(ledger, HOME) if r["kind"] != "other"]
    return [(HOME, run) for run in own[::-1]] + progress.experiment_runs(HOME)


def run_label(choice: tuple[Path, str]) -> str:
    home, run = choice
    return run if home == HOME else f"{home.name}  {home.parent.name} · {home.parent.parent.name}"


def main() -> None:
    st.set_page_config(page_title="Recon", layout="wide", initial_sidebar_state="collapsed")
    variables = "".join(f"--{name}:{value};" for name, value in VARIABLES.items())
    st.html(f"<style>:root{{{variables}}}{(HERE / 'style.css').read_text()}</style>")
    if not (HOME / "ledger.db").exists():
        plain(f"No ledger yet at {HOME / 'ledger.db'}. Start a run with `recon run start`.")
        return
    choices = run_choices()
    with st.container(key="bar"):
        brand, views, runs, live = st.columns([1, 8, 3.4, 1.4], vertical_alignment="center")
        brand.html('<div class="brand"><i></i><i></i>RECON</div>')
        view = views.radio("View", VIEWS, key="view", horizontal=True, label_visibility="collapsed")
        choice = runs.selectbox(
            "Run", choices, key="run", format_func=run_label, label_visibility="collapsed"
        )
        refresh = live.toggle(
            "Live", value=True, help=f"Re-read the ledger every {REFRESH_S}s. Read-only: {HOME}"
        )
    st.fragment(page, run_every=REFRESH_S if refresh else None)(choice, view)


main()
