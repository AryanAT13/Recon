"""The hero banner and the architecture drawing, laid out by hand on the dashboard's canvas."""

import re
from collections.abc import Sequence

from recon.dashboard import CODE, FAINT, HAIRLINE, INK, MODEL, MUTED, PAGE, SERIF, SURFACE
from recon.dashboard.figures import Canvas, Point, polyline
from recon.ledger import Event

REPLAY_S = 8


def hero(ring: str, events: int) -> str:
    """The recorded run draws itself in ledger order, then stays still."""
    ring = re.sub(r'<text.*?</text>|<circle cx="8"[^>]*>|<line x1="2"[^>]*>', "", ring)
    ring = re.sub(
        r'data-tip="#(\d+) [^"]*"',
        lambda m: f'class="r" style="animation-delay:{int(m[1]) / events * REPLAY_S:.2f}s"',
        ring,
    )
    ring = re.sub(
        r'width="660" height="640"', 'x="424" y="4" width="445" height="432"', ring, count=1
    )
    c = Canvas(860, 440)
    c.parts.append(
        "<style>@keyframes r{from{opacity:0}}.r{animation:r .5s ease-out backwards}"
        "@media(prefers-reduced-motion:reduce){.r{animation:none}}</style>"
    )
    c.parts.append(ring)
    c.add("rect", x=32, y=74, width=15, height=15, fill=MODEL)
    c.add("rect", x=49, y=74, width=15, height=15, fill=CODE)
    c.text((30, 148), "RECON", "ink", style="font-size:58px;font-weight:700;letter-spacing:3px")
    c.text((32, 200), "Models propose.", style=f"font:italic 25px {SERIF};fill:{MODEL}")
    c.text((32, 230), "Code disposes.", style=f"font-size:22px;fill:{CODE}")
    for i, line in enumerate(
        (
            "A research desk of language models that",
            "invents trading strategies, inside a harness",
            "of deterministic code built to reject them.",
        )
    ):
        c.text((32, 274 + 19 * i), line, style="font-size:13px")
    c.line((32, 344), (390, 344), HAIRLINE)
    c.text((32, 368), f"right: one real run, all {events} ledger events in the", "s")
    c.text((32, 382), "order they happened. amber was written by a model,", "s")
    c.text((32, 396), "blue computed by code, white decided by a human.", "s")
    return c.svg("Recon: models propose, code disposes. A recorded run drawn as a ring.", PAGE)


WIDTH, HEIGHT = 108.0, 62.0
X = [88.0 + 141 * i for i in range(5)] + [798.0]
TOP, AGENTS, RULES, TOOLS = 140.0, 232.0, 384.0, 556.0


def architecture(events: Sequence[Event]) -> str:
    c = Canvas(860, 846)
    c.text((24, 32), "System architecture and data flow", "l b ink")
    c.text((24, 51), "follow the numbers: one idea, from market facts to a signed memo")
    keys = (("written by a model", MODEL), ("computed by code", CODE), ("decided by a human", INK))
    for (name, ink), x in zip(keys, (414, 564, 706), strict=True):
        c.add("rect", x=x, y=80, width=9, height=9, fill=ink)
        c.text((x + 14, 88), name)
    for y, height in ((120, 356), (520, 178)):
        c.add("rect", x=22, y=y, width=697, height=height, fill=SURFACE, stroke=FAINT)
    c.text((66, RULES + 12), "orchestrator", "b ink")
    c.text((66, RULES + 26), "process", "b ink")
    for i, line in enumerate(("LangGraph state", "machine, saved", "after each step")):
        c.text((66, RULES + 42 + 13 * i), line, "s")
    c.text((34, 686), "evaluator process", "b ink")
    c.text((158, 686), "the only code that can open prices", "s")

    def box(x: float, y: float, title: str, *lines: str, ink: str = CODE, dash: str = "") -> None:
        place = {"x": x - WIDTH / 2, "y": y, "width": WIDTH, "height": HEIGHT}
        c.add("rect", **place, fill=PAGE, stroke=ink, stroke_dasharray=dash or None)
        c.text((x, y + 20), title, "m b ink")
        for i, line in enumerate(lines):
            c.text((x, y + 37 + 13 * i), line, "s m")

    def arrow(*points: Point, ink: str = CODE, n: int = 0, at: Point | None = None) -> None:
        c.path(polyline(points), SURFACE, stroke_width=6)
        c.path(polyline(points), ink, stroke_width=1.5)
        (x1, y1), (x2, y2) = points[-2:]
        dx, dy = (x2 > x1) - (x2 < x1), (y2 > y1) - (y2 < y1)
        back = (x2 - 7 * dx, y2 - 7 * dy)
        sides = [(back[0] + 3.5 * dy, back[1] + 3.5 * dx), (back[0] - 3.5 * dy, back[1] - 3.5 * dx)]
        c.path(polyline([(x2, y2), *sides]) + "Z", fill=ink)
        if n:
            spot = at or ((x1 + x2) / 2, (y1 + y2) / 2)
            c.dot(spot, 8, SURFACE, stroke=ink)
            c.text((spot[0], spot[1] + 3.5), str(n), "s m ink")

    half, mid = WIDTH / 2, HEIGHT / 2
    low, under, gap = AGENTS + HEIGHT, RULES + HEIGHT, 338.0

    # every agent reaches its model through one router
    bus = AGENTS - 16
    c.path(polyline([(X[0] - 30, TOP + 48), (X[0] - 30, bus), (X[4] - 30, bus)]), MODEL)
    for i in (0, 1, 3, 4):
        arrow((X[i] - 30, bus), (X[i] - 30, AGENTS), ink=MODEL)
    arrow((X[0], TOP), (X[0], 104), ink=MODEL)
    arrow((X[0] - 12, 104), (X[0] - 12, TOP), ink=MODEL)

    arrow((X[0] - 36, TOOLS), (X[0] - 36, low), n=1, at=(X[0] - 36, 498))
    arrow((X[0] + half, AGENTS + mid), (X[1] - half, AGENTS + mid), ink=MODEL, n=2)
    arrow((X[1] - 10, low), (X[1] - 10, RULES), ink=MODEL, n=3, at=(X[1] - 10, 362))
    arrow((X[1], under), (X[1], TOOLS), n=4)
    arrow((X[1] + half, TOOLS + mid), (X[2] - half, TOOLS + mid), n=5)
    arrow((X[2], TOOLS), (X[2], under), n=6)
    arrow((X[2], RULES), (X[2], AGENTS + mid), (X[3] - half, AGENTS + mid), n=7)
    arrow((X[3] + 14, low), (X[3] + 14, RULES), ink=MODEL, n=8, at=(X[3] + 14, 362))
    arrow((X[3] - 32, RULES), (X[3] - 32, gap), (X[1] + 30, gap), (X[1] + 30, low))
    c.text((X[2] - 12, gap - 7), "revise", "s e")
    arrow((X[3] - 8, under), (X[3] - 8, TOOLS), n=9, at=(X[3] - 8, 500))
    arrow((X[3] + 12, TOOLS), (X[3] + 12, under))
    c.text((X[3] + 19, 510), "pass or fail", "s")
    lane = (X[3] + X[4]) / 2
    arrow((X[3] + half, RULES + mid), (lane, RULES + mid), (lane, TOP + 48), n=10, at=(lane, gap))
    arrow((X[1] + 24, TOP + 48), (X[1] + 24, AGENTS))
    c.text((X[1] + 31, TOP + 64), "next cycle", "s")
    arrow((X[4] + 16, TOP + 48), (X[4] + 16, AGENTS), n=11, at=(X[4] + 16, 206))
    arrow((X[4], low), (X[4], RULES), ink=MODEL, n=12)
    arrow((X[4] + half, RULES + mid), (X[5] - half, RULES + mid), n=13, at=(731, RULES + mid))
    arrow((X[5] - 20, under), (X[5] - 20, TOOLS + mid), (X[4] + half, TOOLS + mid), ink=INK)
    c.text((X[5] - 26, TOOLS + mid - 8), "once", "s e")

    c.add(
        "rect",
        x=X[0] - half,
        y=72,
        width=WIDTH,
        height=32,
        fill=PAGE,
        stroke=MODEL,
        stroke_dasharray="4 3",
    )
    c.text((X[0], 92), "hosted models", "m ink")
    c.add("rect", x=X[0] - half, y=TOP, width=WIDTH, height=48, fill=PAGE, stroke=CODE)
    c.text((X[0], TOP + 18), "LLM router", "m b ink")
    c.text((X[0], TOP + 34), "pace and failover", "s m")
    bar = X[4] - X[1] + WIDTH
    c.add("rect", x=X[1] - half, y=TOP, width=bar, height=48, fill=PAGE, stroke=CODE)
    centre = (X[1] + X[4]) / 2
    c.text((centre, TOP + 18), "Supervisor", "m b ink")
    c.text((centre, TOP + 34), "budgets, stall detection, resting families, lessons, stop", "s m")

    box(X[0], AGENTS, "Harvester", "describes the", "market", ink=MODEL)
    box(X[1], AGENTS, "Quant", "proposes a thesis", "and a rule", ink=MODEL)
    box(X[3], AGENTS, "Risk Manager", "attacks it, with", "cited evidence", ink=MODEL)
    box(X[4], AGENTS, "Reporter", "drafts the memo,", "no digits allowed", ink=MODEL)
    box(X[1], RULES, "Compiler", "validates and", "fingerprints")
    box(X[2], RULES, "Gatekeeper", "five checks and", "two luck tests")
    box(X[3], RULES, "Arbiter", "approve, revise", "or end, by rule")
    box(X[4], RULES, "Claim Verifier", "fills and checks", "every number")
    box(X[5], RULES, "Human", "reads the memo,", "signs or rejects", ink=INK)
    box(X[0], TOOLS, "Market tools", "statistics of", "unnamed assets")
    box(X[1], TOOLS, "Causality proof", "recompute without", "the future")
    box(X[2], TOOLS, "Backtester", "next-open fills,", "10 bp costs")
    box(X[3], TOOLS, "Holdout", "one bit out,", "budgeted")
    box(X[4], TOOLS, "Final exam", "one use", "per snapshot")

    windows = (
        (X[0] - half, X[2] + half, "development, 2,816 days", FAINT),
        (X[3] - half, X[3] + half, "725 days, sealed", HAIRLINE),
        (X[4] - half, X[4] + half, "483 days, sealed", HAIRLINE),
    )
    for start, end, name, fill in windows:
        c.add("rect", x=start, y=642, width=end - start, height=24, fill=fill)
        c.text(((start + end) / 2, 658), name, "s m ink")
    for x in (X[0], X[1], X[2], X[3], X[4]):
        arrow((x, 642), (x, TOOLS + HEIGHT), ink=MUTED)

    y = 762.0
    c.path(polyline([(22, 452), (9, 452), (9, y + 22), (34, y + 22)]), CODE, stroke_width=1.5)
    c.text((34, y - 14), "ledger", "b ink")
    c.text((86, y - 14), "append-only; each block holds the hash of the one before it", "s")
    picks = [events[i] for i in (0, 1, 2, 3, 4, 5)] + [events[-1]]
    step = 98.0
    for i, e in enumerate(picks):
        x = 34 + step * i
        if i:
            c.line((x - step + 86, y + 22), (x, y + 22), CODE, stroke_width=1.5)
        if i == len(picks) - 1:
            c.text((x - 6, y + 18), "…", "m")
        human = INK if e.kind == "run_end" else CODE
        c.add("rect", x=x, y=y, width=86, height=44, fill=PAGE, stroke=human)
        c.text((x + 43, y + 17), f"#{e.seq} {e.kind.replace('_', ' ')}", "s m ink")
        c.text((x + 43, y + 33), e.hash[:10], "s m")
    c.text(
        (34, y + 64), "the first six blocks and the last one of the real-data run, as recorded", "s"
    )
    arrow((34 + step * 6 + 86, y + 22), (X[5] - half, y + 22))
    box(X[5], y - 9, "Dashboard", "reads the ledger,", "nothing else")
    arrow((X[5] + 24, y - 9), (X[5] + 24, under))
    return c.svg(
        "Architecture: models, deterministic code, an isolated evaluator and a ledger", PAGE
    )
