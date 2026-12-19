"""SVG figures drawn only from ledger records, shared by the dashboard and the docs."""

import html
import math
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from statistics import NormalDist
from typing import Any

import numpy as np

from recon.dashboard import CODE, FAIL, FAINT, HAIRLINE, INK, MODEL, MONO, MUTED, PAGE, SURFACE
from recon.ledger import Event
from recon.orchestrator.progress import Link, describe, drawdown, equity

Point = tuple[float, float]
AUTHORS = {"model_call": MODEL, "agent_output": MODEL, "prompt": MODEL, "approval": INK}
STYLE = (
    f"<style>text{{font:11px {MONO};fill:{MUTED}}}.ink{{fill:{INK}}}.s{{font-size:9.5px}}"
    f".l{{font-size:14px}}.b{{font-weight:600}}.xl{{font-size:26px;font-weight:600}}.e{{text-anchor:end}}"
    ".m{text-anchor:middle}[data-tip]{cursor:crosshair}[data-pick]{cursor:pointer}"
    f".scan{{fill:{INK};fill-opacity:0}}.scan:hover{{fill-opacity:.12}}</style>"
)


class Canvas:
    """Collects SVG elements. All text is escaped, since some of it was written by a model."""

    def __init__(self, width: float, height: float) -> None:
        self.width, self.height = width, height
        self.parts: list[str] = []

    def add(self, tag: str, text: str | None = None, **attrs: Any) -> None:
        shown = "".join(
            f' {name.rstrip("_").replace("_", "-")}="{self._value(value)}"'
            for name, value in attrs.items()
            if value is not None
        )
        self.parts.append(
            f"<{tag}{shown}/>" if text is None else f"<{tag}{shown}>{html.escape(text)}</{tag}>"
        )

    @staticmethod
    def _value(value: Any) -> str:
        return f"{value:.2f}" if isinstance(value, float) else html.escape(str(value))

    def line(self, a: Point, b: Point, stroke: str = HAIRLINE, **attrs: Any) -> None:
        self.add("line", x1=a[0], y1=a[1], x2=b[0], y2=b[1], stroke=stroke, **attrs)

    def path(self, d: str, stroke: str | None = None, fill: str = "none", **attrs: Any) -> None:
        self.add("path", d=d, stroke=stroke, fill=fill, **attrs)

    def dot(self, at: Point, r: float, fill: str, **attrs: Any) -> None:
        self.add("circle", cx=at[0], cy=at[1], r=r, fill=fill, **attrs)

    def text(self, at: Point, text: str, cls: str = "", **attrs: Any) -> None:
        self.add("text", text, x=at[0], y=at[1], class_=cls or None, **attrs)

    def svg(self, label: str, background: str | None = None) -> str:
        box = f'viewBox="0 0 {self.width:g} {self.height:g}"'
        size = f'width="{self.width:g}" height="{self.height:g}"'
        back = f'<rect width="100%" height="100%" fill="{background}"/>' if background else ""
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" {box} {size} role="img" '
            f'aria-label="{html.escape(label)}">{STYLE}{back}{"".join(self.parts)}</svg>'
        )


def polyline(points: Iterable[Point]) -> str:
    return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)


def scale(lo: float, hi: float, start: float, end: float) -> Callable[[float], float]:
    span = (hi - lo) or 1.0
    return lambda v: start + (v - lo) / span * (end - start)


def ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    """Round values covering the range."""
    raw = (hi - lo) / max(count, 1) or 1.0
    power = 10 ** math.floor(math.log10(raw))
    step = min((m * power for m in (1, 2, 2.5, 5, 10)), key=lambda s: abs(s - raw))
    first = math.ceil(lo / step - 1e-9)
    return [round(i * step, 10) for i in range(first, math.floor(hi / step + 1e-9) + 1)]


def empty(width: float, height: float, message: str) -> str:
    c = Canvas(width, height)
    c.text((width / 2, height / 2), message, "m")
    return c.svg(message)


# ---- the provenance ring ---------------------------------------------------------------------

CHORDS = {
    "counts": (CODE, 0.6, 0.24),
    "reads": (MODEL, 0.7, 0.3),
    "derives": (CODE, 0.9, 0.6),
    "cites": (MODEL, 1.3, 0.95),
}


def provenance_ring(events: Sequence[Event], links: Sequence[Link], centre: Sequence[str]) -> str:
    """Every event in order around a ring: model calls point out, evidence links cross inside."""
    if not events:
        return empty(660, 640, "no events yet")
    c = Canvas(660, 640)
    cx, cy, ring, gap = 336.0, 320.0, 224.0, math.radians(9)
    at = {e.seq: i for i, e in enumerate(events)}
    step = (2 * math.pi - 2 * gap) / max(len(events) - 1, 1)

    def polar(index: float, radius: float) -> Point:
        angle = -math.pi / 2 + gap + index * step
        return cx + radius * math.cos(angle), cy + radius * math.sin(angle)

    for kind, (color, width, opacity) in CHORDS.items():
        for link in (x for x in links if x.kind == kind and x.target in at and x.source in at):
            a, b = at[link.source], at[link.target]
            (x1, y1), (x2, y2) = polar(a, ring - 12), polar(b, ring - 12)
            # the pull toward the centre grows with the distance travelled around the ring
            apart = min(abs(a - b) * step, 2 * math.pi - abs(a - b) * step) / math.pi
            mx, my = polar((a + b) / 2, (ring - 12) * (1 - min(1.0, 0.25 + 1.15 * apart)))
            c.path(
                f"M{x1:.1f} {y1:.1f}Q{mx:.1f} {my:.1f} {x2:.1f} {y2:.1f}",
                color,
                stroke_width=width,
                stroke_opacity=opacity,
                data_tip=f"#{link.source} {kind} #{link.target}",
            )

    calls = [e for e in events if e.kind == "model_call"]
    longest = max((e.payload["latency_s"] for e in calls), default=1.0)
    reach = scale(0, longest, ring + 14, ring + 88)
    for mark in [t for t in ticks(0, longest, 2) if t > 0]:
        c.dot((cx, cy), reach(mark), "none", stroke=HAIRLINE, stroke_dasharray="1 5")
        c.text((cx, cy - reach(mark) + 3), f"{mark:g}s", "s m")
    for e in events:
        i, p = at[e.seq], e.payload
        color = AUTHORS.get(e.kind, CODE)
        tip = f"#{e.seq}  {describe(e) or e.kind}"
        c.line(polar(i, ring - 5), polar(i, ring + 4), color, stroke_width=2, data_tip=tip)
        if e.kind == "model_call":
            tip_at = polar(i, reach(p["latency_s"]))
            ok = p["valid"]
            c.line(polar(i, ring + 8), tip_at, MODEL, stroke_width=1.1, data_tip=tip)
            c.dot(tip_at, 2.8, MODEL if ok else PAGE, stroke=MODEL if ok else FAIL, data_tip=tip)
        elif e.kind == "assessment":
            passed = p["gate"]["passed"]
            c.dot(polar(i, ring + 12), 3.2, INK if passed else FAIL, data_tip=tip)
        elif e.kind == "holdout_verdict":
            mark_at = polar(i, ring + 20)
            c.dot(mark_at, 5, INK if p["verdict"] == "pass" else PAGE, stroke=INK, data_tip=tip)

    first = _research_start(events)
    for e in (e for e in events if e.kind == "cycle_end"):
        big = int((at[e.seq] - first) * step > math.pi)
        (x1, y1), (x2, y2) = polar(first - 0.4, ring - 10), polar(at[e.seq] + 0.4, ring - 10)
        r = ring - 10
        c.path(f"M{x1:.1f} {y1:.1f}A{r} {r} 0 {big} 1 {x2:.1f} {y2:.1f}", FAINT, stroke_width=2)
        mid = polar((first + at[e.seq]) / 2, ring - 24)
        outline = {"stroke": PAGE, "stroke_width": 4, "paint_order": "stroke"}
        c.text((mid[0], mid[1] + 3), f"c{e.payload['cycle']}", "s m ink", **outline)
        first = at[e.seq] + 1

    c.dot((cx, cy), 74, SURFACE, stroke=HAIRLINE)
    for i, line in enumerate(centre):
        c.text((cx, cy - 12 + 19 * i), line, "m xl ink" if i == 0 else "m s")
    keys = (
        ("model call, length = seconds", MODEL),
        ("rejected reply, or failed gate", FAIL),
        ("step computed by code", CODE),
    )
    for i, (name, color) in enumerate(keys):
        c.dot((8, 14 + 15 * i), 3.2, PAGE if color == FAIL else color, stroke=color)
        c.text((18, 17 + 15 * i), name, "s")
    names = {"cites": "cites as evidence", "reads": "reads as input"}
    names |= {"derives": "computed from", "counts": "counted as a trial"}
    for i, (kind, name) in enumerate(names.items()):
        color, width, opacity = CHORDS[kind]
        y, n = 586 + 15 * i, sum(x.kind == kind for x in links)
        c.line((2, y - 3), (22, y - 3), color, stroke_width=width + 0.6, stroke_opacity=opacity)
        c.text((28, y), f"{name} ({n})", "s")
    return c.svg(f"Provenance ring: {len(events)} events and {len(links)} links between them")


def _research_start(events: Sequence[Event]) -> int:
    """Index of the first event after the Harvester's brief."""
    briefs = (i for i, e in enumerate(events) if (e.key or "").endswith("/harvest/harvester"))
    return next(briefs, -1) + 1


# ---- the gauntlet ----------------------------------------------------------------------------

# label, the bar as shown, and how far a value can fall short of or clear its bar
CHECKS = {
    "enough_trades": ("trades", "≥ 30", 1.5, 2.0),
    "tolerable_drawdown": ("max drawdown", "≥ −35%", 0.65, 0.35),
    "beats_buy_and_hold": ("Sharpe − hold", "> 0", 1.2, 1.2),
    "positive_in_most_years": ("positive years", "≥ 60%", 0.6, 0.4),
    "survives_higher_costs": ("at 2× cost", "> 0", 1.5, 1.5),
    "deflated_sharpe": ("deflated Sharpe", "P ≥ 0.95", 0.95, 0.05),
    "reality_check": ("reality check", "p ≤ 0.05", 0.95, 0.05),
}


def margins(gate: dict[str, Any], confidence: float, alpha: float) -> dict[str, tuple[float, str]]:
    """Signed distance of every check from its bar, scaled to -1..1, with the value as text."""
    found = {}
    for check in gate["checks"]:
        name, value, bar = check["name"], check["value"], check["threshold"]
        if value is None:
            found[name] = (-1.0, "n/a")
            continue
        log = name == "enough_trades"
        gap = math.log10(max(value, 1) / bar) if log else value - bar
        found[name] = (gap, f"{value:g} against {bar:g}")
    p, rc = gate["deflated_sharpe"]["probability"], gate["reality_check"]["p_value"]
    found["deflated_sharpe"] = (p - confidence, f"P = {p:.3f} against {confidence:g}")
    found["reality_check"] = (alpha - rc, f"p = {rc:.3f} against {alpha:g}")
    return {
        name: (max(-1.0, gap / CHECKS[name][2]) if gap < 0 else min(1.0, gap / CHECKS[name][3]), t)
        for name, (gap, t) in found.items()
    }


def gauntlet(
    rows: Sequence[dict[str, Any]], selected: str | None = None, width: float = 860
) -> str:
    """One thread per strategy across every check; the bar is the centre line of each axis."""
    if not rows:
        return empty(width, 320, "no strategy judged yet")
    c = Canvas(width, 320)
    top, bottom = 46.0, 262.0
    names = [*CHECKS, "arbiter", "holdout"]
    xs = {n: 52 + i * (width - 112) / (len(names) - 1) for i, n in enumerate(names)}
    y = scale(-1, 1, bottom, top)
    ends = {"approve": 1.0, "revise": 0.0, "end": -1.0}
    asked = {"pass": 1.0, "fail": -1.0}
    reach = xs["reality_check"] - 52
    c.add("rect", x=52, y=y(0), width=reach, height=bottom - y(0), fill=FAIL, fill_opacity=0.05)
    c.line((xs["enough_trades"], y(0)), (xs["reality_check"], y(0)), MUTED, stroke_dasharray="6 4")
    for name in names:
        c.line((xs[name], top), (xs[name], bottom), HAIRLINE)
        title, bar = CHECKS[name][:2] if name in CHECKS else (name, "")
        c.text((xs[name], 20), title, "s m ink")
        c.text((xs[name], 33), bar, "s m")
    c.text((8, y(1) + 4), "clears", "s")
    c.text((8, y(0) + 3), "bar", "s")
    c.text((8, y(-1) + 2), "fails", "s")
    for name, spot in ends.items():
        c.text((xs["arbiter"] + 6, y(spot) - 6), name, "s")
    for name, spot in asked.items():
        c.text((xs["holdout"] + 6, y(spot) - 6), name, "s")

    for row in sorted(rows, key=lambda r: (r["step"] == selected, r["decision"] == "approve")):
        chosen, good = row["step"] == selected, row["decision"] == "approve"
        points = {n: (xs[n], y(m)) for n, (m, _) in row["margins"].items()}
        points["arbiter"] = (xs["arbiter"], y(ends[row["decision"]]))
        if row["holdout"] in asked:
            points["holdout"] = (xs["holdout"], y(asked[row["holdout"]]))
        route = [points[n] for n in names if n in points]
        curve = f"M{route[0][0]:.1f} {route[0][1]:.1f}"
        for (x1, y1), (x2, y2) in zip(route, route[1:], strict=False):
            mid = (x1 + x2) / 2
            curve += f"C{mid:.1f} {y1:.1f} {mid:.1f} {y2:.1f} {x2:.1f} {y2:.1f}"
        tip = f"{row['step']}  {row['family']}  {row['decision']}"
        look: dict[str, Any] = {"stroke_width": 2.4 if chosen else 1.6 if good else 1.0}
        look["stroke_opacity"] = 1.0 if chosen or good else 0.4
        c.path(curve, CODE if chosen else INK if good else MUTED, data_tip=tip, **look)
        c.path(curve, "transparent", stroke_width=9, data_tip=tip, data_pick=row["step"])
        for name, (margin, value) in row["margins"].items():
            passed = margin >= 0
            about = f"{row['step']}  {CHECKS[name][0]}: {value}"
            mark = {"data_tip": about, "data_pick": row["step"]}
            c.dot(points[name], 3 if passed else 2.6, CODE if passed else FAIL, **mark)
    for name in CHECKS:
        cleared = sum(r["margins"][name][0] >= 0 for r in rows)
        c.text((xs[name], 284), f"{cleared}/{len(rows)}", "m ink")
    c.text((xs["arbiter"], 284), f"{sum(r['decision'] == 'approve' for r in rows)} approved", "s m")
    c.text((xs["holdout"], 284), f"{sum(r['holdout'] == 'pass' for r in rows)} passed", "s m")
    c.text((52, 308), "each axis is scaled to its own range; blue clears the bar, rose fails", "s")
    return c.svg(f"Gate margins of {len(rows)} strategies")


# ---- equity and drawdown ---------------------------------------------------------------------


def equity_curve(result: dict[str, Any], width: float = 800) -> str:
    """Growth of one unit and its drawdown, strategy against holding the same basket."""
    c = Canvas(width, 440)
    left, right = 42.0, width - 12
    wealth = equity(result)
    days = len(wealth["strategy"])
    x = scale(0, days - 1, left, right)
    panes = (
        (wealth, (24.0, 284.0), "growth of 1", "{:g}"),
        ({k: drawdown(v) for k, v in wealth.items()}, (312.0, 414.0), "drawdown", "{:.0%}"),
    )
    every = max(1, days // 900)
    for curves, (top, bottom), title, style in panes:
        values = [v for curve in curves.values() for v in curve]
        y = scale(min(values), max(values), bottom, top)
        for t in ticks(min(values), max(values), 5 if top < 100 else 3):
            c.line((left, y(t)), (right, y(t)), HAIRLINE)
            c.text((left - 6, y(t) + 3), style.format(t), "s e")
        c.text((left, top - 8), title, "s")
        for name, color in (("buy_and_hold", MUTED), ("strategy", CODE)):
            points = [(x(d), y(curves[name][d])) for d in range(0, days, every)]
            c.path(polyline(points), color, stroke_width=1.2 if color == MUTED else 1.7)
    for t in ticks(0, days - 1, 8):
        c.text((x(t), 432), f"{t:,.0f}", "s m")
    for i, (name, color) in enumerate((("strategy", CODE), ("buy and hold", MUTED))):
        c.line((right - 210 + 92 * i, 13), (right - 192 + 92 * i, 13), color, stroke_width=2)
        c.text((right - 186 + 92 * i, 16), name, "s")
    # invisible columns that name the day's values and light up as a crosshair
    stride = max(1, days // 160)
    falls = panes[1][0]
    for d in range(0, days, stride):
        tip = (
            f"day {d:,}  strategy {wealth['strategy'][d]:.3f} ({falls['strategy'][d]:.1%})  "
            f"hold {wealth['buy_and_hold'][d]:.3f} ({falls['buy_and_hold'][d]:.1%})"
        )
        box = x(stride) - x(0)
        c.add("rect", x=x(d) - box / 2, y=20, width=box, height=396, class_="scan", data_tip=tip)
    return c.svg("Growth and drawdown of the strategy against buy and hold")


# ---- search discipline -----------------------------------------------------------------------


def luck_bar(
    rows: Sequence[dict[str, Any]],
    curve: Sequence[tuple[int, float]],
    selected: str | None = None,
    width: float = 420,
    height: float = 272,
) -> str:
    """Active Sharpe of each strategy, with its error, against the bar that rises per trial."""
    if not rows:
        return empty(width, height, "no strategy judged yet")
    c = Canvas(width, height)
    left, right, top, bottom = 44.0, width - 14, 16.0, height - 34
    most = max(r["trials"] for r in rows)
    shown = [(n, v) for n, v in curve if n <= max(most * 1.15, 4)]
    lows = [r["sharpe"] - r["error"] for r in rows] + [v for _, v in shown]
    highs = [r["sharpe"] + r["error"] for r in rows] + [v for _, v in shown]
    x = scale(0.4, shown[-1][0], left, right)
    y = scale(min(lows) - 0.1, max(highs) + 0.15, bottom, top)
    for t in ticks(min(lows), max(highs), 5):
        c.line((left, y(t)), (right, y(t)), HAIRLINE)
        c.text((left - 6, y(t) + 3), f"{t:g}", "s e")
    every = max(1, round(shown[-1][0] / 7))
    for n in range(every, shown[-1][0] + 1, every):
        c.text((x(n), bottom + 14), str(n), "s m")
    c.text((right, bottom + 28), "distinct strategies tried on this snapshot", "s e")
    c.text((left, 10), "annualized Sharpe of active returns, ±1 standard error", "s")
    band = [(x(n), y(v)) for n, v in shown]
    floor = f"L{band[-1][0]:.1f} {bottom:.1f}L{band[0][0]:.1f} {bottom:.1f}Z"
    c.path(polyline(band) + floor, fill=FAIL, fill_opacity=0.06)
    c.path(polyline(band), MUTED, stroke_width=1.5, stroke_dasharray="6 4")
    c.text((right, band[-1][1] - 6), "luckiest of n with no skill", "s e")
    for r in rows:
        at = (x(r["trials"]), y(r["sharpe"]))
        tip = (
            f"{r['step']}  Sharpe {r['sharpe']:.2f} ± {r['error']:.2f}, "
            f"luck {r['luck'] or 0:.2f} after {r['trials']} trials, P = {r['probability']:.3f}"
        )
        color = INK if r["probability"] >= 0.95 else CODE
        spread = ((at[0], y(r["sharpe"] - r["error"])), (at[0], y(r["sharpe"] + r["error"])))
        c.line(*spread, color, stroke_opacity=0.55, data_tip=tip)
        big = r["step"] == selected
        look = {"stroke": INK if big else PAGE, "stroke_width": 1.5, "data_tip": tip}
        c.dot(at, 5.5 if big else 4, color, data_pick=r["step"], **look)
    return c.svg("Active Sharpe of each strategy against the expected luck bar")


def sharpe_density(row: dict[str, Any], width: float = 680, height: float = 220) -> str:
    """The deflated Sharpe as an area: how much of the estimate lies beyond the luck bar."""
    if not row["error"]:
        return empty(width, height, "no active returns to test")
    c = Canvas(width, height)
    left, right, top, bottom = 14.0, width - 14, 34.0, height - 30
    sharpe, error, luck = row["sharpe"], row["error"], row["luck"] or 0.0
    lo, hi = min(sharpe - 4 * error, luck - error), max(sharpe + 4 * error, luck + error)
    x, density = scale(lo, hi, left, right), NormalDist(sharpe, error)
    y = scale(0, density.pdf(sharpe), bottom, top)
    grid = np.linspace(lo, hi, 160)
    beyond = np.concatenate([[luck], grid[grid > luck]])
    area = polyline((x(v), y(density.pdf(v))) for v in beyond)
    c.path(
        f"{area}L{right:.1f} {bottom:.1f}L{x(luck):.1f} {bottom:.1f}Z", fill=CODE, fill_opacity=0.35
    )
    c.path(polyline((x(v), y(density.pdf(v))) for v in grid), CODE, stroke_width=2)
    for t in ticks(lo, hi, 6):
        c.text((x(t), bottom + 14), f"{t:g}", "s m")
    c.line((left, bottom), (right, bottom), FAINT)
    c.line((x(luck), top - 14), (x(luck), bottom), MUTED, stroke_width=1.5, stroke_dasharray="6 4")
    flip = x(luck) > width * 0.6
    side = {"cls": "s e" if flip else "s"}
    c.text((x(luck) + (-6 if flip else 6), top - 8), f"luck bar {luck:.2f}", **side)
    c.text((left, 12), f"P(true Sharpe > luck) = {row['probability']:.3f}", "ink")
    c.text((right, 12), "needs 0.950", "s e")
    c.text((right, height - 3), "annualized Sharpe of active returns", "s e")
    return c.svg("Sampling distribution of the Sharpe ratio against the luck bar")


def null_histogram(
    maxima: np.ndarray, check: dict[str, Any], width: float = 680, height: float = 220
) -> str:
    """White's reality check: the luckiest trial in each resample, and where the candidate sits."""
    c = Canvas(width, height)
    left, right, top, bottom = 14.0, width - 14, 34.0, height - 30
    stat = check["t_stat"]
    lo, hi = min(float(maxima.min()), stat) - 0.3, max(float(maxima.max()), stat) + 0.3
    counts, edges = np.histogram(maxima, bins=44, range=(lo, hi))
    x, y = scale(lo, hi, left, right), scale(0, float(counts.max()), bottom, top)
    for n, a, b in zip(counts, edges, edges[1:], strict=False):
        if n:
            beaten = (a + b) / 2 >= stat
            tip = f"{n} of {len(maxima)} resamples between {a:.2f} and {b:.2f}"
            c.add(
                "rect",
                x=x(a) + 1,
                y=y(float(n)),
                width=x(b) - x(a) - 2,
                height=bottom - y(float(n)),
                fill=FAIL if beaten else FAINT,
                fill_opacity=0.65 if beaten else 1.0,
                data_tip=tip,
            )
    for t in ticks(lo, hi, 6):
        c.text((x(t), bottom + 14), f"{t:g}", "s m")
    c.line((left, bottom), (right, bottom), FAINT)
    c.line((x(stat), top - 14), (x(stat), bottom), INK, stroke_width=1.5)
    flip = x(stat) > width * 0.6
    spot = (x(stat) + (-6 if flip else 6), top - 8)
    c.text(spot, f"this strategy, t = {stat:.2f}", "s ink e" if flip else "s ink")
    c.text((left, 12), f"p = {check['p_value']:.3f}", "ink")
    c.text((right, 12), "needs 0.050 or less", "s e")
    c.text((right, height - 3), f"best t-statistic of {check['trials']} trials with no edge", "s e")
    return c.svg("Bootstrap distribution behind the reality check")


# ---- the flight recorder ---------------------------------------------------------------------

LANES = {
    "harvester": MODEL,
    "quant": MODEL,
    "risk_manager": MODEL,
    "reporter": MODEL,
    "evaluator": CODE,
    "judge": CODE,
    "supervisor": CODE,
    "verifier": CODE,
    "human": INK,
}
LANE_OF = {
    "tool_call": "evaluator",
    "attempt": "evaluator",
    "backtest": "evaluator",
    "holdout_verdict": "evaluator",
    "assessment": "judge",
    "cycle_end": "supervisor",
    "run_stopped": "supervisor",
    "verification": "verifier",
    "approval_requested": "human",
    "approval": "human",
}
IDLE_S, BREAK_PX = 45.0, 46.0


def timeline(events: Sequence[Event], width: float = 1360) -> str:
    """Who was working when, on the wall clock; long waits are cut out and marked."""
    spans = []
    for e in events:
        end = datetime.fromisoformat(e.recorded_at).timestamp()
        live = e.kind == "model_call" and e.payload["source"] == "live"
        lane = e.payload["role"] if e.kind == "model_call" else LANE_OF.get(e.kind)
        if lane in LANES:
            spans.append((end - (e.payload["latency_s"] if live else 0.0), end, lane, e))
    if not spans:
        return empty(width, 240, "no activity yet")
    row, top = 22.0, 26.0
    c = Canvas(width, top + row * len(LANES) + 26)
    floor = top + row * len(LANES)
    edges = sorted({t for s in spans for t in s[:2]})
    gaps = [(a, b) for a, b in zip(edges, edges[1:], strict=False) if b - a > IDLE_S]
    busy = [g for g in gaps if not any(s[0] < g[1] and s[1] > g[0] for s in spans)]
    worked = (edges[-1] - edges[0]) - sum(b - a for a, b in busy)
    left, right = 104.0, width - 12
    px = (right - left - BREAK_PX * len(busy)) / max(worked, 1.0)

    def x(t: float) -> float:
        cut = sum(min(max(t - a, 0.0), b - a) for a, b in busy)
        jumps = sum(min(max(t - a, 0.0) / (b - a), 1.0) for a, b in busy)
        return left + (t - edges[0] - cut) * px + jumps * BREAK_PX

    for i, (name, color) in enumerate(LANES.items()):
        y = top + row * (i + 0.5)
        c.line((left, y), (right, y), HAIRLINE)
        c.dot((6, y), 3, color)
        c.text((16, y + 4), name.replace("_", " "), "s")
    first = _research_start(events)
    begin = datetime.fromisoformat(events[max(first - 1, 0)].recorded_at).timestamp()
    for e in (e for e in events if e.kind == "cycle_end"):
        end = datetime.fromisoformat(e.recorded_at).timestamp()
        c.line((x(end), top), (x(end), floor), FAINT, stroke_dasharray="1 4")
        if x(end) - x(begin) > 22:
            c.text(((x(begin) + x(end)) / 2, 16), f"c{e.payload['cycle']}", "s m")
        begin = end
    unit, size = ("s", 1) if worked < 120 else ("m", 60)
    for mark in ticks(0, worked / size, 12):
        c.text((x(edges[0] + mark * size), floor + 16), f"{mark:g}{unit}", "s m")
    for a, b in busy:
        mid = (x(a) + x(b)) / 2
        c.add("rect", x=x(a) + 4, y=top, width=BREAK_PX - 8, height=floor - top, fill=PAGE)
        c.text((mid, top + 12), "wait", "s m")
        c.text((mid, top + 24), f"{(b - a) / 60:.0f} min", "s m ink")
    for since, until, lane, e in spans:
        y = top + row * (list(LANES).index(lane) + 0.5)
        tip = f"#{e.seq}  {describe(e) or e.kind}"
        if e.kind == "model_call":
            ok = e.payload["valid"]
            c.add(
                "rect",
                x=x(since),
                y=y - 5,
                width=max(x(until) - x(since), 2.0),
                height=10,
                fill=MODEL if ok else PAGE,
                stroke=MODEL if ok else FAIL,
                data_tip=tip,
            )
        elif e.kind == "assessment":
            c.dot((x(until), y), 4, INK if e.payload["gate"]["passed"] else FAIL, data_tip=tip)
        else:
            ink = LANES[lane]
            c.add("rect", x=x(until) - 1, y=y - 5, width=2.4, height=10, fill=ink, data_tip=tip)
    return c.svg(f"Timeline of {len(events)} events")


# ---- benchmarks ------------------------------------------------------------------------------


def forest(
    rows: Sequence[tuple[str, str, int, int, tuple[float, float]]],
    colors: dict[str, str],
    width: float = 700,
) -> str:
    """Shares of runs with 95% intervals, grouped by world. Rows: group, name, hits, runs, CI."""
    groups = list(dict.fromkeys(r[0] for r in rows))
    c = Canvas(width, 30 + 20 * len(rows) + 34 * len(groups))
    left, right, y = 222.0, width - 52, 0.0
    x = scale(0, 1, left, right)
    for t in (0, 0.25, 0.5, 0.75, 1):
        c.line((x(t), 6), (x(t), c.height - 20), HAIRLINE)
        c.text((x(t), c.height - 6), f"{t:.0%}", "s m")
    for group in groups:
        y += 14
        c.text((4, y), group, "s ink")
        for _, label, hits, runs, (low, high) in (r for r in rows if r[0] == group):
            y += 20
            color = colors[label]
            c.text((left - 12, y), label, "s e")
            c.line((x(low), y - 3), (x(high), y - 3), color, stroke_width=2, stroke_opacity=0.55)
            c.dot((x(hits / runs), y - 3), 4.5, color, stroke=PAGE, stroke_width=2)
            c.text((width - 4, y), f"{hits}/{runs}", "s e ink")
        y += 20
    return c.svg("Share of runs with a holdout pass, with 95% Wilson intervals")


def run_matrix(rows: Sequence[dict[str, Any]], width: float = 700) -> str:
    """One mark per benchmark run: filled if a strategy passed the holdout, rose if it was false."""
    arms = list(dict.fromkeys((r["experiment"], r["arm"]) for r in rows))
    worlds = sorted({(r["beta"], r["seed"]) for r in rows})
    c = Canvas(width, 44 + 20 * len(arms) + 22)
    left = 290.0
    x = {
        w: left + 20 + i * (width - left - 40) / max(len(worlds) - 1, 1)
        for i, w in enumerate(worlds)
    }
    for beta in dict.fromkeys(b for b, _ in worlds):
        mine = [x[w] for w in worlds if w[0] == beta]
        c.text(
            (sum(mine) / len(mine), 14), "no signal" if beta == 0 else f"β = {beta:g}", "s m ink"
        )
        c.line((mine[0] - 12, 20), (mine[-1] + 12, 20), FAINT)
    for w in worlds:
        c.text((x[w], 34), f"s{w[1]}", "s m")
    for i, (experiment, arm) in enumerate(arms):
        y = 56.0 + 20 * i
        if i == 0 or arms[i - 1][0] != experiment:
            c.text((4, y), experiment, "s ink")
            c.line((0, y - 13), (width, y - 13), HAIRLINE)
        c.text((left - 12, y), arm, "s e")
        for r in (r for r in rows if (r["experiment"], r["arm"]) == (experiment, arm)):
            color = INK if r["beta"] else FAIL
            hit = r["holdout_passes"] > 0
            tip = (
                f"{r['run']}: {r['tried']} tried, {r['approved']} approved, "
                f"{r['holdout_passes']} passed the holdout"
            )
            look = {"stroke": color if hit else FAINT, "stroke_width": 1.5, "data_tip": tip}
            c.dot((x[(r["beta"], r["seed"])], y - 3), 6, color if hit else PAGE, **look)
    c.dot((10, c.height - 9), 5, INK)
    c.text((22, c.height - 6), "true detection", "s")
    c.dot((150, c.height - 9), 5, FAIL)
    c.text((162, c.height - 6), "false discovery", "s")
    c.dot((296, c.height - 9), 5, PAGE, stroke=FAINT, stroke_width=1.5)
    c.text((308, c.height - 6), "nothing passed the holdout", "s")
    return c.svg(f"Outcome of {len(rows)} benchmark runs")
