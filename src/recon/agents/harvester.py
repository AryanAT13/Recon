"""Harvester: turns the development-window statistics into a short, cited brief."""

from pydantic import Field

from recon.agents.base import AgentContext, Outcome, load_prompt, run_structured
from recon.agents.refs import check_placeholders, facts, placeholders, ref, unbound_statistics
from recon.config import Brief, Frozen
from recon.evaluator.client import EvaluatorClient, recorded_call
from recon.evaluator.stats import TOOLS
from recon.ledger import Ledger

PROMPT = load_prompt("harvester")


class Observation(Frozen):
    text: str = Field(min_length=10, max_length=500)
    cites: list[int] = Field(min_length=1, max_length=4)


class HarvestBrief(Frozen):
    observations: list[Observation] = Field(min_length=3, max_length=8)


def gather(
    ledger: Ledger, run_id: str, client: EvaluatorClient, step: str | None = None
) -> dict[str, int]:
    """Runs every Harvester tool once; returns tool name -> ledger event number."""

    def key(tool: str) -> str | None:
        return None if step is None else f"{step}/{tool}"

    return {tool: recorded_call(ledger, run_id, client, tool, key(tool)).seq for tool in TOOLS}


def check(brief: HarvestBrief, ledger: Ledger, calls: dict[str, int]) -> list[str]:
    allowed = set(calls.values())
    errors = []
    for i, obs in enumerate(brief.observations):
        where = f"observations.{i}"
        errors += [f"{where}.cites: unknown event {c}" for c in obs.cites if c not in allowed]
        errors += [f"{where}.text: {e}" for e in check_placeholders(obs.text, ledger, allowed)]
        errors += [f"{where}.text: {e}" for e in unbound_statistics(obs.text)]
        seqs = (b.partition(":")[0].strip() for _, b in placeholders(obs.text))
        cited = {int(seq) for seq in seqs if seq.isdecimal()}
        if missing := cited - set(obs.cites):
            errors.append(f"{where}.cites: add {sorted(missing)}, which the text refers to")
    return errors


def fallback(ledger: Ledger, calls: dict[str, int]) -> HarvestBrief:
    auto = calls["return_autocorrelation"]
    one_day = ledger.event(auto).payload["result"]["1d"]["median"] or 0
    regimes = calls["market_regimes"]
    segments = ledger.event(regimes).payload["result"]["segments"]
    worst = min(range(len(segments)), key=lambda i: segments[i]["annualized_return"] or 0)
    corr, vol, volume = (
        calls["correlation_structure"],
        calls["volatility_profile"],
        calls["volume_profile"],
    )
    notes = [
        (
            f"One-day returns tend to {'continue' if one_day > 0 else 'reverse'} "
            f"(median autocorrelation {ref(auto, 'result.1d.median')}; twenty-day "
            f"{ref(auto, 'result.20d.median')}), which favours "
            f"{'trend following' if one_day > 0 else 'short-horizon mean reversion'}.",
            [auto],
        ),
        (
            f"Assets move together: median pairwise correlation "
            f"{ref(corr, 'result.pairwise_corr.median')}, first component share "
            f"{ref(corr, 'result.first_component_share')}, so broad baskets share one driver.",
            [corr],
        ),
        (
            f"Volatility varies across assets from {ref(vol, 'result.annualized_vol_summary.min')} "
            f"to {ref(vol, 'result.annualized_vol_summary.max')} and clusters in time "
            f"({ref(vol, 'result.abs_return_autocorr_lag1.median')}), which suits "
            "volatility-regime filters.",
            [vol],
        ),
        (
            f"The weakest stretch of the period returned "
            f"{ref(regimes, f'result.segments.{worst}.annualized_return')} a year with drawdown "
            f"{ref(regimes, f'result.segments.{worst}.max_drawdown')}; rules should survive it.",
            [regimes],
        ),
        (
            f"Large moves come with heavy volume (correlation "
            f"{ref(volume, 'result.abs_return_vs_volume_ratio_corr.median')}), so volume can "
            "confirm breakouts.",
            [volume],
        ),
    ]
    return HarvestBrief(observations=[Observation(text=t, cites=c) for t, c in notes])


def harvest(
    ctx: AgentContext, calls: dict[str, int], brief: Brief, step: str | None = None
) -> Outcome[HarvestBrief]:
    lines = []
    for tool, seq in calls.items():
        lines.append(f"[event {seq}] {tool}")
        lines += [f"  {line}" for line in facts(seq, ctx.ledger.event(seq).payload)]
    fields = {
        "brief": "\n".join(
            [f"themes: {', '.join(brief.themes) or 'none'}"]
            + [f"preference: {p}" for p in brief.preferences]
        ),
        "facts": "\n".join(lines),
    }
    return run_structured(
        ctx,
        "harvester",
        PROMPT,
        fields,
        HarvestBrief,
        lambda b: check(b, ctx.ledger, calls),
        lambda: fallback(ctx.ledger, calls),
        step,
    )
