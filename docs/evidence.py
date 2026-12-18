"""Rebuilds the figures in docs/assets and docs/evidence.json from the runs in $RECON_HOME."""

import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path += [str(ROOT / "tests"), str(ROOT / "docs")]

from diagram import architecture, hero  # noqa: E402
from test_causality import LOOKAHEAD_BUGS, _probe  # noqa: E402

from recon.anonymize import Anonymizer  # noqa: E402
from recon.config import derive_seed  # noqa: E402
from recon.dashboard import CODE, FAIL, FAINT, HAIRLINE, INK, MODEL, MUTED, PAGE  # noqa: E402
from recon.dashboard.figures import (  # noqa: E402
    Canvas,
    forest,
    gauntlet,
    luck_bar,
    margins,
    null_histogram,
    polyline,
    provenance_ring,
    run_matrix,
    scale,
    sharpe_density,
    ticks,
    timeline,
)
from recon.data.manifest import read_manifest  # noqa: E402
from recon.data.snapshot import load_prices  # noqa: E402
from recon.evaluator import indicators  # noqa: E402
from recon.evaluator.backtest import backtest  # noqa: E402
from recon.evaluator.causality import check_causality  # noqa: E402
from recon.evaluator.client import EvaluatorClient  # noqa: E402
from recon.evaluator.market import Market  # noqa: E402
from recon.experiments.report import collect, pooled, wilson  # noqa: E402
from recon.experiments.spec import load_experiment  # noqa: E402
from recon.judge.gatekeeper import (  # noqa: E402
    YEAR,
    GatePolicy,
    active_returns,
    expected_max_sharpe,
    failed_checks,
    reality_check,
)
from recon.ledger import Ledger  # noqa: E402
from recon.orchestrator import progress  # noqa: E402
from recon.strategy.sample import sample_strategy  # noqa: E402

HOME = Path(os.environ.get("RECON_HOME", ROOT / "var"))
ASSETS = ROOT / "docs" / "assets"
NAMES = ("null_world", "planted_power", "debate_ablation", "model_reliability", "reproducibility")
REAL, PLANTED = "real-v1", ("planted_power", "crew", "b030-s2", "crew-b030-s2")
POLICY = GatePolicy()
facts: dict[str, Any] = {}


def save(name: str, svg: str) -> None:
    svg = re.sub(r' data-(tip|pick)="[^"]*"', "", svg)  # hover text does nothing inside an image
    (ASSETS / f"{name}.svg").write_text(svg + "\n")


def frame(title: str, note: str, *rows: list[str]) -> str:
    """Places finished figures in rows on one titled 860-wide panel."""
    c = Canvas(860, 0)
    c.text((24, 32), title, "l b ink")
    c.text((24, 51), note)
    y = 70.0
    for row in rows:
        x, tallest = 24.0, 0.0
        for svg in row:
            found = re.search(r'width="([\d.]+)" height="([\d.]+)"', svg)
            assert found
            width, height = float(found[1]), float(found[2])
            c.parts.append(svg.replace("<svg ", f'<svg x="{x:g}" y="{y:g}" ', 1))
            x, tallest = x + width + 24, max(tallest, height)
        y += tallest + 22
    c.height = y
    return c.svg(f"{title}: {note}", PAGE)


def world(snapshot: str) -> Market:
    manifest = read_manifest(HOME, snapshot)
    return Market.from_prices(load_prices(HOME, snapshot, "dev"), Anonymizer(manifest.tickers, 1))


def judged(ledger: Ledger, run: str) -> list[dict[str, Any]]:
    rows = progress.strategies(ledger, run)
    for row in rows:
        gate = ledger.event(row["assessment_seq"]).payload["gate"]
        row["step"] = f"c{row['cycle']}/r{row['round']}"
        row["margins"] = margins(gate, POLICY.dsr_confidence, POLICY.reality_check_alpha)
    return rows


# ---- recorded runs ---------------------------------------------------------------------------


def real_run() -> None:
    with Ledger(HOME / "ledger.db", readonly=True) as ledger:
        events = list(ledger.events(REAL))
        links = progress.links(ledger, REAL)
        rows = judged(ledger, REAL)
        t = progress.telemetry(ledger, REAL)
        search = progress.search(ledger, REAL)
        curve = progress.luck_curve(search[0]["days"], 60)
    centre = (str(len(events)), "events on the chain", f"head {events[-1].hash[:8]}")
    save("hero", hero(provenance_ring(events, links, centre), len(events)))
    save("architecture", architecture(events))
    ring = provenance_ring(events, links, centre).replace('width="660"', 'width="812"', 1)
    ring = ring.replace('height="640"', 'height="680"', 1)
    note = "each tick is a ledger event, each chord links a step to what it used"
    save("provenance", frame("The real-data run, every step", note, [ring]))
    note = "who was working when; hollow bars are replies the checks rejected"
    save("timeline", frame("Flight recorder", note, [timeline(events, 812)]))
    best = max(rows, key=lambda r: r["sharpe"])
    note = "one thread per strategy; below the dashed bar it fails that check"
    with Ledger(HOME.joinpath("experiments", *PLANTED[:3], "ledger.db"), readonly=True) as other:
        planted = judged(other, PLANTED[3])
    winner = next(r["step"] for r in planted if r["decision"] == "approve")
    save("gauntlet-real", frame("Real market", note, [gauntlet(rows, best["step"], 812)]))
    title = "World with a planted signal, β = 0.3"
    save("gauntlet-planted", frame(title, note, [gauntlet(planted, winner, 812)]))
    note = "active Sharpe of all 16 strategies against a bar that rises with every trial"
    chart = luck_bar(search, curve, best["step"], 812, 300)
    save("search", frame("Search discipline on real data", note, [chart]))
    facts["real"] = {
        "events": len(events),
        "links": len(links),
        "strategies": len(rows),
        "approved": sum(r["decision"] == "approve" for r in rows),
        "model_calls": sum(e.kind == "model_call" for e in events),
        "tokens": [t.tokens_in, t.tokens_out],
        "mean_latency_s": round(t.mean_latency_s or 0, 2),
        "best": {k: best[k] for k in ("step", "key", "sharpe")},
        "head": events[-1].hash,
    }


def verdicts() -> None:
    """The two luck tests for the best real strategy and for one that was approved."""
    rows = []
    planted = HOME.joinpath("experiments", *PLANTED[:3], "ledger.db")
    for path, run in ((HOME / "ledger.db", REAL), (planted, PLANTED[3])):
        with Ledger(path, readonly=True) as ledger:
            found = judged(ledger, run)
            row = max(found, key=lambda r: (r["decision"] == "approve", r["sharpe"]))
            test = next(s for s in progress.search(ledger, run) if s["step"] == row["step"])
            payload = ledger.event(row["backtest_seq"]).payload
            check = ledger.event(row["assessment_seq"]).payload["gate"]["reality_check"]
            maxima = progress.reality_null(ledger, row["assessment_seq"])
            rows.append([sharpe_density(test, 394, 200), null_histogram(maxima, check, 394, 200)])
            facts[f"worked_{run}"] = worked(payload["result"], test["trials"]) | {"check": check}
    note = "top: best strategy on real data, rejected. bottom: planted signal, approved"
    save("verdicts", frame("Two luck tests, two outcomes", note, *rows))


def worked(result: dict[str, Any], trials: int) -> dict[str, Any]:
    """Every intermediate of the deflated Sharpe, for the worked example."""
    a = active_returns(result)
    z = (a - a.mean()) / a.std(ddof=1)
    sr, t = a.mean() / a.std(ddof=1), len(a)
    skew, kurtosis = float((z**3).mean()), float((z**4).mean())
    luck = expected_max_sharpe(trials, 1 / t)
    spread = math.sqrt(1 - skew * sr + (kurtosis - 1) / 4 * sr**2)
    values = {"T": t, "N": trials, "exposure": result["exposure"], "sr_daily": sr}
    values |= {"skew": skew, "kurtosis": kurtosis, "luck_daily": luck}
    values |= {"z": (sr - luck) * math.sqrt(t - 1) / spread}
    values |= {"sr_annual": sr * math.sqrt(YEAR), "luck_annual": luck * math.sqrt(YEAR)}
    return {k: round(v, 5) if isinstance(v, float) else v for k, v in values.items()}


def benchmarks() -> None:
    specs = [load_experiment(ROOT / "configs" / "experiments" / f"{n}.yaml") for n in NAMES]
    results = [(s.name, r) for s in specs for r in collect(HOME, s)]
    rates = [(w, n, k, runs) for w, n, k, runs in pooled([r for _, r in results]) if runs]
    names = list(dict.fromkeys(r[1] for r in rates))
    inks = dict(zip(names, (INK, CODE, FAIL, FAINT), strict=True))
    note = "share of runs that accept at least one strategy, with 95% intervals"
    chart = forest([(*r, wilson(r[2], r[3])) for r in rates], inks, 812)
    save("benchmark", frame("Signal against luck", note, [chart]))
    marks = [
        {"experiment": name, "arm": r.arm, "beta": r.world.beta, "seed": r.world.seed}
        | {k: getattr(r, k) for k in ("run", "tried", "approved", "holdout_passes")}
        for name, r in results
    ]
    note = "filled: something passed the holdout. hollow: nothing did"
    save("runs", frame("All 50 benchmark runs", note, [run_matrix(marks, 812)]))
    facts["benchmark"] = {f"{w} | {n}": [k, runs] for w, n, k, runs in rates}


def ledgers() -> list[tuple[str, str, str, Path]]:
    found = []
    for name in NAMES:
        for path in sorted((HOME / "experiments" / name).glob("*/*/ledger.db")):
            if "~" not in path.parent.name:
                found.append((name, path.parent.parent.name, path.parent.name, path))
    return found


def funnel() -> None:
    """How many strategies are left after each layer, by world."""
    stages = ("tried", "beat hold", "five checks", "luck tests", "arbiter", "holdout")
    counts: dict[str, list[int]] = {w: [0] * len(stages) for w in ("b000", "b030", "real")}
    sources = [(w.split("-")[0], path) for _, _, w, path in ledgers()]
    for tag, path in [*sources, ("real", HOME / "ledger.db")]:
        if tag not in counts:
            continue
        with Ledger(path, readonly=True) as ledger:
            naive = {}
            for e in ledger.events(kind="backtest"):
                m, b = e.payload["result"]["metrics"], e.payload["result"]["benchmark"]
                naive[e.payload["key"]] = (m["sharpe"] or 0) > max(b["sharpe"] or 0, 0)
            passed = {
                e.payload["key"]
                for e in ledger.events(kind="holdout_verdict")
                if e.payload["verdict"] == "pass"
            }
            final = {e.payload["key"]: e.payload for e in ledger.events(kind="assessment")}
            for key, p in final.items():
                structural = all(c["passed"] for c in p["gate"]["checks"])
                counts[tag][0] += 1
                counts[tag][1] += naive[key]
                counts[tag][2] += structural
                counts[tag][3] += structural and not failed_checks(p["gate"])
                counts[tag][4] += p["decision"]["action"] == "approve"
                counts[tag][5] += key in passed
    c = Canvas(812, 214)
    titles = {"b000": "no signal", "b030": "planted β = 0.3", "real": "real market"}
    inks = {"b000": MUTED, "b030": CODE, "real": INK}
    for i, (tag, values) in enumerate(counts.items()):
        left = 8.0 + i * 274
        y = scale(0, 1, 168, 46)
        c.text((left, 14), f"{titles[tag]}, {values[0]:,} strategies", "ink")
        c.line((left, 168), (left + 254, 168), FAINT)
        for j, (stage, n) in enumerate(zip(stages, values, strict=True)):
            x, share = left + 4 + j * 43, n / values[0]
            top = y(share)
            c.add("rect", x=x, y=top, width=30, height=168 - top, fill=inks[tag], fill_opacity=0.8)
            c.text((x + 15, top - 6), str(n), "m ink" if n else "m")
            for k, word in enumerate(stage.split(" ")):
                c.text((x + 15, 184 + 12 * k), word, "s m")
    note = "strategies still standing after each layer; bars are shares of those tried"
    save("funnel", frame("What each layer removes", note, [c.svg("funnel")]))
    facts["funnel"] = {tag: dict(zip(stages, v, strict=True)) for tag, v in counts.items()}


def luck() -> None:
    """Best Sharpe found so far in each random search, against what the formula expects."""
    paths: dict[str, list[list[float]]] = defaultdict(list)
    days = 0
    for _, arm, tag, path in ledgers():
        if not arm.startswith("random"):
            continue
        with Ledger(path, readonly=True) as ledger:
            seen: dict[str, np.ndarray] = {}
            for e in ledger.events(kind="backtest"):
                seen.setdefault(e.payload["key"], active_returns(e.payload["result"]))
        days = len(next(iter(seen.values())))
        spread = [(a.mean(), a.std(ddof=1)) for a in seen.values()]
        sharpes = [m / s * math.sqrt(YEAR) if s > 0 else 0.0 for m, s in spread]
        paths[tag.split("-")[0]].append(list(np.maximum.accumulate(sharpes)))
    c = Canvas(812, 320)
    left, right, top, bottom = 40.0, 640.0, 12.0, 286.0
    x, y = scale(1, 60, left, right), scale(-1, 4, bottom, top)
    for t in ticks(-1, 4, 5):
        c.line((left, y(t)), (right, y(t)), HAIRLINE)
        c.text((left - 8, y(t) + 4), f"{t:g}", "e")
    for n in (1, 10, 20, 30, 40, 50, 60):
        c.text((x(n), bottom + 16), str(n), "m")
    c.text((right, bottom + 31), "random strategies tried", "e")
    for tag, color, width in (("b000", MUTED, 1.2), ("b030", CODE, 2.0)):
        for path in paths[tag]:
            steps = [(x(1), y(max(path[0], -1)))]
            for n, (before, now) in enumerate(zip(path, path[1:], strict=False), 2):
                steps += [(x(n), y(max(before, -1))), (x(n), y(max(now, -1)))]
            c.path(polyline(steps), color, stroke_width=width, stroke_opacity=0.85)
    bar = [expected_max_sharpe(n, 1 / days) * math.sqrt(YEAR) for n in range(1, 61)]
    line = polyline((x(n), y(v)) for n, v in enumerate(bar, 1))
    c.path(line, INK, stroke_width=2, stroke_dasharray="7 5")
    ends = [p[-1] for p in paths["b000"]]
    c.text((right + 12, y(np.mean([p[-1] for p in paths["b030"]]))), "planted β = 0.3", "ink")
    c.text((right + 12, y(bar[-1]) - 8), f"formula: {bar[-1]:.2f}", "ink")
    c.text((right + 12, y(0.2)), f"{len(ends)} searches of noise", "")
    c.text((right + 12, y(0.2) + 15), f"ended {min(ends):.2f} to {max(ends):.2f}", "")
    note = "best active Sharpe so far in each search, against the expected luckiest of n"
    save("luck", frame("Luck, predicted and observed", note, [c.svg("luck")]))
    facts["luck"] = {"formula_60": round(bar[-1], 3), "null_best": [round(v, 3) for v in ends]}
    facts["luck"]["planted_best"] = [round(p[-1], 3) for p in paths["b030"]]


# ---- measurements on synthetic worlds --------------------------------------------------------


def snapshots() -> dict[str, str]:
    found = sorted(p.name for p in (HOME / "snapshots").iterdir())
    return {
        "null": next(s for s in found if "-null-s1-" in s),
        "planted": next(s for s in found if "-planted-b030-k5-s1-" in s),
    }


def forecast_skill() -> None:
    c = Canvas(812, 250)
    facts["forecast"] = {}
    for i, (name, snapshot) in enumerate(snapshots().items()):
        market = world(snapshot)
        guess = indicators.ml_forecast(market, 5).to_numpy()
        close = np.log(market.close.to_numpy())
        ahead = np.full_like(close, np.nan)
        ahead[:-5] = close[5:] - close[:-5]
        known = np.isfinite(guess) & np.isfinite(ahead)
        g, a = guess[known], ahead[known]
        group = np.asarray(pd.qcut(g, 10, labels=False))
        means = [float(a[group == d].mean() * 1e4) for d in range(10)]
        corr = float(np.corrcoef(g, a)[0, 1])
        facts["forecast"][name] = {
            "corr": round(corr, 3),
            "deciles_bp": np.round(means, 1).tolist(),
        }
        left = 44.0 + i * 404
        y = scale(-160, 130, 216, 26)
        c.text(
            (left, 12), f"{'no signal' if i == 0 else 'planted β = 0.3'}, ρ = {corr:+.3f}", "ink"
        )
        for t in (-150, -100, -50, 0, 50, 100):
            c.line((left, y(t)), (left + 360, y(t)), FAINT if t == 0 else HAIRLINE)
            c.text((left - 6, y(t) + 4), f"{t}", "e")
        for d, value in enumerate(means):
            top, height = min(y(value), y(0)), abs(y(value) - y(0))
            c.add("rect", x=left + 6 + d * 35, y=top, width=30, height=max(height, 1), fill=CODE)
            c.text((left + 21 + d * 35, 232), str(d + 1), "s m")
        c.text((left + 360, 246), "decile of the forecast", "s e")
    note = "mean 5-day return that followed, in basis points, by decile of ml_forecast"
    save("forecast", frame("The learned signal finds only what is there", note, [c.svg("f")]))


def lookahead() -> None:
    """Breaks the indicators on purpose, then asks the backtest and the causality check."""
    market = world(snapshots()["null"])
    rows = []

    def measure(bug: str, strategy: Any, target: tuple[Any, str], broken: Any) -> None:
        owner, name = target
        original = owner[name] if isinstance(owner, dict) else getattr(owner, name)
        put = owner.__setitem__ if isinstance(owner, dict) else lambda k, v: setattr(owner, k, v)
        market.cache.clear()
        honest = backtest(strategy, market)["metrics"]["sharpe"]
        put(name, broken)
        market.cache.clear()
        wrong = backtest(strategy, market)["metrics"]["sharpe"]
        report = check_causality(strategy, market, seed=1)
        put(name, original)
        rows.append((bug, honest, wrong, not report["passed"]))

    for bug, (name, broken, right) in LOOKAHEAD_BUGS.items():
        measure(bug, _probe(name, right), (indicators.FUNCTIONS, name), broken)
    unseen = (indicators, "last_known_row")
    measure("ml_unseen_outcomes", _probe("ml_forecast", 0.0), unseen, lambda day, horizon: day)
    market.cache.clear()
    rows.sort(key=lambda r: r[2] - r[1], reverse=True)
    c = Canvas(812, 40 + 21 * len(rows) + 30)
    left, right = 220.0, 660.0
    x = scale(-1.5, 4, left, right)
    c.dot((left, 8), 4, CODE)
    c.text((left + 10, 12), "honest indicator")
    c.dot((left + 140, 8), 4, FAIL)
    c.text((left + 150, 12), "with the bug")
    c.text((812, 12), "causality check", "e")
    floor = 36 + 21 * len(rows)
    for t in range(-1, 5):
        c.line((x(t), 26), (x(t), floor), FAINT if t == 0 else HAIRLINE)
        c.text((x(t), floor + 16), str(t), "m")
    c.text((right, floor + 31), "backtest Sharpe in a market with no signal", "e")
    for i, (bug, honest, wrong, caught) in enumerate(rows):
        y = 40.0 + 21 * i
        c.text((left - 14, y + 4), bug.replace("_", " "), "e")
        c.line((x(honest), y), (x(wrong), y), MUTED, stroke_width=1.5)
        c.dot((x(honest), y), 4, CODE, stroke=PAGE, stroke_width=1.5)
        c.dot((x(wrong), y), 4, FAIL, stroke=PAGE, stroke_width=1.5)
        c.text((812, y + 4), "caught" if caught else "MISSED", "e ink")
    better = sum(w - h > 0.1 for _, h, w, _ in rows)
    note = f"{len(rows)} injected bugs; only {better} of them make the backtest look better"
    save("lookahead", frame("Look-ahead bugs rarely look like miracles", note, [c.svg("bugs")]))
    facts["lookahead"] = [
        dict(zip(("bug", "honest", "buggy", "caught"), r, strict=True)) for r in rows
    ]


def speed() -> None:
    """Seconds per recorded model call, next to the same machine's deterministic steps."""
    groups: dict[str, list[float]] = defaultdict(list)
    for path in [*(p for *_, p in ledgers()), HOME / "ledger.db"]:
        with Ledger(path, readonly=True) as ledger:
            for e in ledger.events(kind="model_call"):
                if e.payload["source"] == "live":
                    groups[e.payload["model"].split("/")[-1]].append(e.payload["latency_s"])
    models = sorted(groups, key=lambda m: median(groups[m]))
    snapshot = snapshots()["planted"]
    rng, labels = random.Random(7), world(snapshot).labels
    trials = []
    with EvaluatorClient(HOME, snapshot, seed=1, run_id="timing") as evaluator:
        for _ in range(60):
            strategy = sample_strategy(rng, labels).strategy.model_dump(mode="json")
            for step, method in (("causality check", "check_causality"), ("backtest", "backtest")):
                start = time.perf_counter()
                result = evaluator.call(method, strategy=strategy)
                groups[step].append(time.perf_counter() - start)
            trials.append(active_returns(result))
    stacked = np.vstack(trials)
    for candidate in stacked[:20]:
        start = time.perf_counter()
        reality_check(candidate, stacked, POLICY, derive_seed(1, "gate"))
        groups["reality check, 60 trials"].append(time.perf_counter() - start)
    order = ["backtest", "causality check", "reality check, 60 trials", *models]
    c = Canvas(812, 34 * len(order) + 34)
    left, right = 250.0, 730.0
    x = scale(math.log10(0.01), math.log10(100), left, right)
    floor = 34.0 * len(order) + 4
    for t, name in ((0.01, "10 ms"), (0.1, "100 ms"), (1, "1 s"), (10, "10 s"), (100, "100 s")):
        c.line((x(math.log10(t)), 4), (x(math.log10(t)), floor), HAIRLINE)
        c.text((x(math.log10(t)), floor + 18), name, "m")
    jitter = random.Random(0)
    for i, name in enumerate(order):
        y, color = 22.0 + 34 * i, MODEL if name in models else CODE
        c.text((left - 16, y + 4), name, "e")
        for v in groups[name]:
            at = (x(math.log10(max(v, 0.01))), y + jitter.uniform(-8, 8))
            c.dot(at, 2, color, fill_opacity=0.45)
        middle = median(groups[name])
        at_x = x(math.log10(middle))
        c.line((at_x, y - 12), (at_x, y + 12), INK, stroke_width=2)
        c.text(
            (812, y + 4), f"{middle:.2f} s" if middle >= 1 else f"{middle * 1e3:.0f} ms", "e ink"
        )
    note = "every recorded live call and 60 timed strategies; white marks the median, log scale"
    save("speed", frame("Where the time goes", note, [c.svg("speed")]))
    facts["speed_median_s"] = {n: round(median(groups[n]), 4) for n in order}
    facts["speed_n"] = {n: len(groups[n]) for n in order}


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    for build in (real_run, verdicts, benchmarks, funnel, luck, forecast_skill, lookahead, speed):
        build()
        print("built", build.__name__)
    (ROOT / "docs" / "evidence.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False))
