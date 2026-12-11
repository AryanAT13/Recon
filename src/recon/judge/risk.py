"""Risk Manager's automatic checks. They always run and the model cannot drop them."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from recon.config import Frozen
from recon.strategy.compiler import Compiled

Severity = Literal["low", "medium", "high", "severe"]


class Objection(Frozen):
    code: str
    severity: Severity
    message: str
    source: Literal["auto", "judgement"] = "auto"
    evidence: dict[str, Any] = {}
    evidence_ref: int | None = None


@dataclass(frozen=True)
class RiskPolicy:
    deep_drawdown: float = -0.25
    concentrated_share: float = 0.6
    min_assets: int = 3
    perfect_sharpe: float = 3.0
    perfect_win_rate: float = 0.85
    min_trades: int = 30
    max_complexity: int = 10


def automatic_objections(
    result: dict[str, Any],
    compiled: Compiled,
    earlier_skeletons: Mapping[str, str],
    policy: RiskPolicy = RiskPolicy(),
) -> list[Objection]:
    """`earlier_skeletons` maps the skeleton of each earlier attempt to its fingerprint."""
    metrics, trades = result["metrics"], result["trades"]
    sharpe, costs = metrics["sharpe"] or 0.0, result["cost_sensitivity"]
    concentration = result["concentration"]
    found: list[Objection] = []

    def flag(code: str, severity: Severity, message: str, **evidence: Any) -> None:
        found.append(Objection(code=code, severity=severity, message=message, evidence=evidence))

    if sharpe > policy.perfect_sharpe or (
        (trades["win_rate"] or 0) > policy.perfect_win_rate and trades["count"] >= policy.min_trades
    ):
        flag(
            "suspiciously_perfect",
            "severe",
            "result is too good to be credible; suspect a bug",
            sharpe=sharpe,
            win_rate=trades["win_rate"],
        )
    if (metrics["max_drawdown"] or 0) < policy.deep_drawdown:
        flag("deep_drawdown", "high", "drawdown is too deep", max_drawdown=metrics["max_drawdown"])
    if (costs["3x"] or 0) <= 0 < sharpe:
        flag(
            "cost_fragile", "high", "edge disappears at triple trading costs", sharpe_3x=costs["3x"]
        )
    if trades["count"] < policy.min_trades:
        flag("too_few_trades", "high", "too few trades to judge", trades=trades["count"])
    if concentration["assets_traded"] < policy.min_assets:
        flag(
            "too_few_assets",
            "high",
            "depends on very few assets",
            assets_traded=concentration["assets_traded"],
        )
    elif (concentration["top3_gain_share"] or 0) > policy.concentrated_share:
        flag(
            "concentrated",
            "medium",
            "most gains come from three assets",
            top3_gain_share=concentration["top3_gain_share"],
        )
    if compiled.complexity > policy.max_complexity:
        flag(
            "complex", "medium", "rule is more complex than needed", complexity=compiled.complexity
        )
    earlier = earlier_skeletons.get(compiled.skeleton)
    if earlier is not None and earlier != compiled.fingerprint:
        flag("near_duplicate", "medium", "near-duplicate of an earlier attempt", earlier=earlier)
    return found
