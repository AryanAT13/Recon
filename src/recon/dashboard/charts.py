"""Altair charts for one strategy and for model behaviour, in the dashboard's palette."""

from typing import Any

import altair as alt
import pandas as pd

from recon.dashboard import CODE, FAIL, FAINT, HAIRLINE, INK, MODEL, MONO, MUTED, SURFACE


def styled(chart: Any) -> Any:
    axis = {"gridColor": HAIRLINE, "domainColor": FAINT, "tickColor": FAINT}
    axis |= {"labelColor": MUTED, "titleColor": MUTED, "titleFontWeight": "normal"}
    return (
        chart.configure(background="transparent", font=MONO)
        .configure_axis(**axis, labelFontSize=10, titleFontSize=10)
        .configure_view(strokeWidth=0)
        .configure_legend(labelColor=INK, orient="top", title=None, labelFontSize=10)
    )


def costs(result: dict[str, Any]) -> Any:
    table = pd.DataFrame(
        [{"costs": k, "sharpe": v} for k, v in result["cost_sensitivity"].items() if v is not None]
    )
    bars = (
        alt.Chart(table)
        .mark_bar(color=CODE, size=22)
        .encode(
            x=alt.X("costs:N", title="trading costs", sort=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("sharpe:Q", title="Sharpe"),
            tooltip=["costs", alt.Tooltip("sharpe:Q", format=".4f")],
        )
    )
    layers = bars + alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=FAINT).encode(y="y:Q")
    if (bench := result["benchmark"]["sharpe"]) is not None:
        rule = alt.Chart(pd.DataFrame({"y": [bench]})).mark_rule(color=MUTED, strokeDash=[6, 4])
        layers = layers + rule.encode(y="y:Q", tooltip=[alt.Tooltip("y:Q", title="buy and hold")])
    return styled(layers.properties(height=210))


def yearly(result: dict[str, Any]) -> Any:
    table = pd.DataFrame(
        [
            {"year": y["year"], "sharpe": y["sharpe"], "return": y["return"]}
            | {"sign": "positive" if y["sharpe"] >= 0 else "negative"}
            for y in result["yearly"]
            if y["sharpe"] is not None
        ]
    )
    sign = alt.Scale(domain=["positive", "negative"], range=[CODE, FAIL])
    bars = (
        alt.Chart(table)
        .mark_bar(size=18)
        .encode(
            x=alt.X(
                "year:O",
                title="year of the development window",
                axis=alt.Axis(labelAngle=0),
                scale=alt.Scale(domain=[y["year"] for y in result["yearly"]]),
            ),
            y=alt.Y("sharpe:Q", title="Sharpe"),
            color=alt.Color("sign:N", scale=sign),
            tooltip=[
                "year",
                alt.Tooltip("sharpe:Q", format=".3f"),
                alt.Tooltip("return:Q", format=".2%"),
            ],
        )
    )
    return styled(bars.properties(height=210))


def outcomes(roles: list[dict[str, Any]]) -> Any:
    """Amber while the model's own answer was used, steel where code had to step in."""
    names = {"first_try_valid": "valid first time", "repaired": "after repair"}
    names |= {"fallbacks": "fallback (code)"}
    table = pd.DataFrame(roles).melt(
        id_vars="role", value_vars=list(names), var_name="outcome", value_name="count"
    )
    table["outcome"] = table["outcome"].map(names)
    colors = alt.Scale(domain=list(names.values()), range=[MODEL, "#6b4f24", CODE])
    bars = (
        alt.Chart(table)
        .mark_bar(size=20, stroke=SURFACE, strokeWidth=2)
        .encode(
            y=alt.Y("role:N", title=None),
            x=alt.X("count:Q", title="agent outputs", axis=alt.Axis(tickMinStep=1, format="d")),
            color=alt.Color("outcome:N", scale=colors),
            tooltip=["role", "outcome", "count"],
        )
    )
    return styled(bars.properties(height=220))


def latency(calls: list[dict[str, Any]]) -> Any:
    reply = ["accepted", "rejected"]
    points = (
        alt.Chart(pd.DataFrame(calls))
        .mark_point(size=60, filled=True)
        .encode(
            x=alt.X("call:Q", title="model call, in order"),
            y=alt.Y("latency_s:Q", title="seconds"),
            color=alt.Color("reply:N", scale=alt.Scale(domain=reply, range=[MODEL, FAIL])),
            shape=alt.Shape("reply:N", scale=alt.Scale(domain=reply, range=["circle", "cross"])),
            tooltip=["call", "role", "attempt", "reply", "latency_s"],
        )
    )
    return styled(points.properties(height=220))
