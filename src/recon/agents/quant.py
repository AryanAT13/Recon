"""Quant Researcher: chooses a family and writes or revises a strategy. It never backtests."""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import Field, WithJsonSchema

from recon.agents.base import AgentContext, Outcome, load_prompt, run_structured
from recon.config import FAMILIES, Family, Frozen
from recon.judge.risk import Objection
from recon.strategy.compiler import Compiled, CompileFailed, compile_strategy
from recon.strategy.language import INDICATORS

PROMPT = load_prompt("quant")
MAX_LESSONS = 8

UNIT_NOTES = {
    "price": "a price level; compare only with other price indicators",
    "return": "fractional return over the window, e.g. 0.05 is +5%",
    "position": "where the close sits in its window range, 0 = low, 1 = high",
    "volume": "volume over its window average, 1 = normal",
    "vol": "annualized volatility, typically 0.1 to 0.6",
    "atr": "average true range over close, typically 0.01 to 0.05",
}

LANGUAGE = "\n".join(
    [
        'Indicators ({"ind": name, "window": days}); highest/lowest use prior days only:',
        *(
            f"- {name}: window {spec.window[0]}-{spec.window[1]}"
            if spec.window
            else f"- {name}: no window"
            for name, spec in INDICATORS.items()
        ),
        "ml_forecast is a learned forecast of the return over the next `window` days, refit "
        "monthly by walk-forward ridge regression on past data only.",
        "Units (only compare equal units, or an indicator with a number):",
        *(
            f"- {unit}: {', '.join(n for n, s in INDICATORS.items() if s.unit == unit)}: {note}"
            for unit, note in UNIT_NOTES.items()
        ),
        'Comparisons: {"op": "gt"|"lt"|"crosses_above"|"crosses_below", "left": X, "right": Y}',
        'Logic: {"op": "and"|"or", "args": [2-4 conditions]}, {"op": "not", "arg": condition}',
        "Nesting depth at most 3; keep rules short (complexity limit 14).",
        'Strategy fields: family, basket ("all" or a list of labels), entry, optional exit,',
        "stop_loss (0.01-0.5), atr_stop (0.5-6 ATRs), max_holding_days (1-250),",
        "position_size (0.1-1). It needs an exit, a stop or a holding limit.",
    ]
)

TEMPLATES: dict[Family, dict[str, Any]] = {
    "trend": {
        "family": "trend",
        "entry": {
            "op": "crosses_above",
            "left": {"ind": "sma", "window": 20},
            "right": {"ind": "sma", "window": 100},
        },
        "exit": {
            "op": "lt",
            "left": {"ind": "sma", "window": 20},
            "right": {"ind": "sma", "window": 100},
        },
    },
    "mean_reversion": {
        "family": "mean_reversion",
        "entry": {"op": "lt", "left": {"ind": "range_position", "window": 10}, "right": 0.1},
        "exit": {"op": "gt", "left": {"ind": "range_position", "window": 10}, "right": 0.6},
        "stop_loss": 0.08,
        "max_holding_days": 10,
    },
    "breakout": {
        "family": "breakout",
        "entry": {"op": "gt", "left": {"ind": "close"}, "right": {"ind": "highest", "window": 50}},
        "exit": {"op": "lt", "left": {"ind": "close"}, "right": {"ind": "lowest", "window": 20}},
        "atr_stop": 3,
    },
    "volatility_regime": {
        "family": "volatility_regime",
        "entry": {
            "op": "and",
            "args": [
                {
                    "op": "lt",
                    "left": {"ind": "har_vol"},
                    "right": {"ind": "volatility", "window": 60},
                },
                {"op": "gt", "left": {"ind": "momentum", "window": 60}, "right": 0},
            ],
        },
        "exit": {"op": "gt", "left": {"ind": "har_vol"}, "right": 0.45},
        "max_holding_days": 60,
    },
    "volume_confirmation": {
        "family": "volume_confirmation",
        "entry": {
            "op": "and",
            "args": [
                {"op": "gt", "left": {"ind": "momentum", "window": 20}, "right": 0},
                {"op": "gt", "left": {"ind": "volume_ratio", "window": 20}, "right": 1.5},
            ],
        },
        "exit": {"op": "lt", "left": {"ind": "momentum", "window": 20}, "right": 0},
    },
    "combination": {
        "family": "combination",
        "entry": {
            "op": "and",
            "args": [
                {"op": "gt", "left": {"ind": "close"}, "right": {"ind": "sma", "window": 100}},
                {"op": "lt", "left": {"ind": "range_position", "window": 10}, "right": 0.2},
            ],
        },
        "exit": {"op": "gt", "left": {"ind": "range_position", "window": 10}, "right": 0.7},
        "max_holding_days": 20,
    },
}


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


def _strategy_schema() -> dict[str, Any]:
    """The language as a JSON schema, nested to the depth limit, so decoding is guided."""
    operand = {
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "ind": {"type": "string", "enum": list(INDICATORS)},
                    "window": {"type": ["integer", "null"]},
                },
                "required": ["ind"],
            },
            {"type": "number"},
        ]
    }
    compare = {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["gt", "lt", "crosses_above", "crosses_below"]},
            "left": operand,
            "right": operand,
        },
        "required": ["op", "left", "right"],
    }
    negated = {
        "type": "object",
        "properties": {"op": {"type": "string", "enum": ["not"]}, "arg": compare},
        "required": ["op", "arg"],
    }
    logic = {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["and", "or"]},
            # comparisons only here: nesting "not" inside and/or overflows Gemini's decoder
            "args": {
                "type": "array",
                "items": compare,
                "minItems": 2,
                "maxItems": 4,
            },
        },
        "required": ["op", "args"],
    }
    condition = {"anyOf": [compare, logic, negated]}
    return {
        "type": "object",
        "properties": {
            "family": {"type": "string", "enum": list(FAMILIES)},
            "basket": {
                "anyOf": [
                    {"type": "string", "enum": ["all"]},
                    {"type": "array", "items": {"type": "string"}},
                ]
            },
            "entry": condition,
            "exit": _nullable(condition),
            "stop_loss": {"type": ["number", "null"]},
            "atr_stop": {"type": ["number", "null"]},
            "max_holding_days": {"type": ["integer", "null"]},
            "position_size": {"type": "number"},
        },
        "required": ["family", "basket", "entry"],
    }


StrategyField = Annotated[dict[str, Any] | None, WithJsonSchema(_nullable(_strategy_schema()))]


class ObjectionResponse(Frozen):
    code: str
    response: str = Field(max_length=400)


class QuantProposal(Frozen):
    action: Literal["propose", "decline"]
    family: Family | None = None
    thesis: str = Field(min_length=10, max_length=800)
    strategy: StrategyField = None
    responses: list[ObjectionResponse] = []


@dataclass(frozen=True)
class Previous:
    """All that carries between debate rounds: the last strategy, its results, the objections."""

    compiled: Compiled
    thesis: str
    results: str
    gate_reasons: list[str]
    objections: list[Objection]


@dataclass(frozen=True)
class QuantInput:
    labels: Sequence[str]
    allowed: Sequence[Family]
    resting: Sequence[Family]
    brief: Sequence[str]
    lessons: Sequence[str] = ()
    strategies_left: int = 60
    cycles_left: int = 12
    round_number: int = 1
    previous: Previous | None = None
    examples: Sequence[Family] = field(default=("trend", "breakout"))

    @property
    def open_families(self) -> list[Family]:
        return [f for f in self.allowed if f not in self.resting]


def proposal_compiles(proposal: QuantProposal, labels: Sequence[str]) -> Compiled:
    strategy = {"family": proposal.family} | (proposal.strategy or {})
    return compile_strategy(strategy, labels)


def _where(loc: str) -> str:
    return loc if loc.startswith("strategy") else f"strategy.{loc}"


def check(proposal: QuantProposal, inp: QuantInput) -> list[str]:
    if proposal.action == "decline":
        return []
    errors = []
    if inp.previous is None and proposal.family not in inp.open_families:
        errors.append(f"family: choose one of {inp.open_families}")
    if inp.previous and proposal.family != inp.previous.compiled.strategy.family:
        errors.append(f"family: a revision must stay in {inp.previous.compiled.strategy.family}")
    if proposal.strategy is None:
        errors.append("strategy: required when proposing")
    else:
        if proposal.strategy.get("family", proposal.family) != proposal.family:
            errors.append("strategy.family: must match the chosen family")
        try:
            proposal_compiles(proposal, inp.labels)
        except CompileFailed as exc:
            errors += [f"{_where(e['loc'])}: {e['message']}" for e in exc.errors]
    if inp.previous:
        answered = {r.code for r in proposal.responses}
        missing = [o.code for o in inp.previous.objections if o.code not in answered]
        if missing:
            errors.append(f"responses: answer every objection; missing {missing}")
    return errors


def fallback(inp: QuantInput) -> QuantProposal:
    """First round: the family's template. Revisions: withdraw, which ends the cycle cleanly."""
    if inp.previous is not None or not inp.open_families:
        return QuantProposal(action="decline", thesis="No valid proposal could be produced.")
    family = inp.open_families[0]
    return QuantProposal(
        action="propose",
        family=family,
        thesis=f"Baseline {family.replace('_', ' ')} template; no valid proposal arrived.",
        strategy=TEMPLATES[family],
    )


def _task(inp: QuantInput) -> str:
    if inp.previous is None:
        return (
            f"Round {inp.round_number}. Choose one open family and propose a strategy for it, "
            "or decline if no sensible idea remains."
        )
    prev = inp.previous
    objections = "\n".join(f"- {o.code} ({o.severity}): {o.message}" for o in prev.objections)
    return "\n".join(
        [
            f"Round {inp.round_number}: revise your last strategy within its family, or decline.",
            f"Last strategy: {prev.compiled.description}",
            json.dumps(prev.compiled.strategy.model_dump(mode="json", exclude_none=True)),
            f"Your thesis: {prev.thesis}",
            f"Results: {prev.results}",
            "Gatekeeper: " + ("; ".join(prev.gate_reasons) or "passed"),
            "Objections (answer each in responses, by code):",
            objections or "- none",
        ]
    )


def propose(ctx: AgentContext, inp: QuantInput, step: str | None = None) -> Outcome[QuantProposal]:
    examples = "\n".join(json.dumps(TEMPLATES[f]) for f in inp.examples)
    fields = {
        "language": LANGUAGE,
        "templates": examples,
        "brief": "\n".join(f"- {line}" for line in inp.brief) or "- none",
        "lessons": "\n".join(f"- {line}" for line in inp.lessons[-MAX_LESSONS:]) or "- none yet",
        "families": f"open: {', '.join(inp.open_families) or 'none'}; resting: "
        f"{', '.join(inp.resting) or 'none'}",
        "budget": f"{inp.strategies_left} strategies and {inp.cycles_left} cycles left; "
        f"{len(inp.labels)} assets labelled {inp.labels[0]} to {inp.labels[-1]}",
        "task": _task(inp),
    }
    return run_structured(
        ctx,
        "quant",
        PROMPT,
        fields,
        QuantProposal,
        lambda p: check(p, inp),
        lambda: fallback(inp),
        step,
    )
