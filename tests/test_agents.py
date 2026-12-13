import json
from pathlib import Path
from typing import Any

import pytest
from conftest import ScriptedProvider, agent_context
from test_gatekeeper import report

from recon.agents import harvester, quant, reporter, risk_manager
from recon.agents.base import Prompt, compact_schema, extract_json, load_prompt, run_structured
from recon.agents.refs import (
    any_digits,
    check_placeholders,
    ref,
    render,
    resolve,
    unbound_statistics,
)
from recon.anonymize import LeakError
from recon.config import Frozen
from recon.data.manifest import Manifest
from recon.evaluator.client import EvaluatorClient
from recon.judge.risk import Objection
from recon.ledger import Ledger
from recon.llm.providers import ProviderRejected
from recon.strategy.compiler import compile_strategy

LABELS = [f"A{i:02d}" for i in range(1, 7)]
GARBLED = [
    "not json at all",
    '{"truncated": ',
    '{"observations": "wrong type"}',
    "```json\n{}\n```",
]
TEST_PROMPT = Prompt("echo", "You are the Tester.", "Say $word.")


class Echo(Frozen):
    word: str


def echo(ledger: Ledger, replies: list[object], word: str = "hi") -> Any:
    provider = ScriptedProvider(replies=replies)
    outcome = run_structured(
        agent_context(ledger, provider),
        "tester",
        TEST_PROMPT,
        {"word": word},
        Echo,
        lambda e: [] if e.word == "ok" else ["word: must be ok"],
        lambda: Echo(word="fallback"),
    )
    return outcome, provider


def test_valid_reply_is_recorded_with_prompt_version(ledger: Ledger) -> None:
    outcome, _ = echo(ledger, [{"word": "ok"}])
    assert (outcome.fallback, outcome.first_try_valid, outcome.attempts) == (False, True, 1)
    (call,) = ledger.events("r1", "model_call")
    assert call.payload["prompt_version"] == TEST_PROMPT.version
    assert call.payload["valid"] and call.payload["reply_text"] == '{"word": "ok"}'
    echo(ledger, [{"word": "ok"}])
    assert len(list(ledger.events("r1", "prompt"))) == 1


def test_invalid_replies_are_repaired_then_fall_back(ledger: Ledger) -> None:
    outcome, provider = echo(ledger, ["garbage", {"word": "bad"}, {"word": "ok"}])
    assert (outcome.value.word, outcome.attempts, outcome.first_try_valid) == ("ok", 3, False)
    assert "not valid JSON" in provider.requests[1].prompt
    assert "word: must be ok" in provider.requests[2].prompt

    outcome, _ = echo(ledger, ["garbage"])
    assert outcome.fallback and outcome.value.word == "fallback"
    assert outcome.reason == "no valid reply after 3 attempts"


def test_unavailable_models_fall_back(ledger: Ledger) -> None:
    outcome, _ = echo(ledger, [ProviderRejected("model retired")])
    assert outcome.fallback and "model retired" in outcome.reason


def test_outbound_text_is_leak_linted(ledger: Ledger) -> None:
    with pytest.raises(LeakError):
        echo(ledger, [{"word": "ok"}], word="Apple")
    _, provider = echo(ledger, [{"word": "MSFT"}, {"word": "ok"}])
    assert "MSFT" not in provider.requests[1].prompt
    assert "omitted" in provider.requests[1].prompt


def test_schema_is_inlined_and_json_extraction_is_tolerant() -> None:
    schema = json.dumps(compact_schema(quant.QuantProposal))
    assert "$ref" not in schema and '"title"' not in schema and "crosses_above" in schema
    assert extract_json('<think>hmm {}</think>```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        extract_json("no object here")


def test_prompts_load_with_distinct_versions() -> None:
    prompts = [load_prompt(n) for n in ("harvester", "quant", "risk_manager", "reporter")]
    assert len({p.version for p in prompts}) == 4
    assert all(p.system.startswith("You are the") for p in prompts)


def test_placeholders_resolve_and_comparisons_are_checked(ledger: Ledger) -> None:
    seq = ledger.append("r1", "tool_call", {"result": {"a": {"b": [1.5, 2.5]}, "s": "x"}}).seq
    assert resolve(ledger, f"{seq}:result.a.b.1") == 2.5
    bad = {
        "{{ref:999:result.a}}": "does not exist",
        f"{{{{ref:{seq}:result.missing}}}}": "no value",
        f"{{{{ref:{seq}:result.s}}}}": "not a number",
        f"{{{{cmp:{seq}:result.a.b.0|gt|{seq}:result.a.b.1}}}}": "is false",
        f"{{{{cmp:{seq}:result.a.b.0|bigger|{seq}:result.a.b.1}}}}": "must look like",
        "{{ref:12": "broken placeholder",
    }
    for text, message in bad.items():
        assert message in " ".join(check_placeholders(text, ledger)), text
    assert "not among" in check_placeholders(ref(seq, "result.a.b.0"), ledger, allowed={0})[0]
    good = f"{ref(seq, 'result.a.b.0')} is {{{{cmp:{seq}:result.a.b.0|lt|{seq}:result.a.b.1}}}}"
    assert check_placeholders(good, ledger) == []
    assert render(good, ledger) == "1.5 is below"


def test_only_unbound_statistics_are_flagged_in_internal_text() -> None:
    assert unbound_statistics("A07 broke its 20-day high, a top-3 mover") == []
    assert len(unbound_statistics("median 0.08 and 35% of days")) == 2
    assert unbound_statistics("median {{ref:3:result.1d.median}}") == []
    assert any_digits("A07 led") and any_digits("about 3x costs")
    assert any_digits("cited {{ref:3:result.1d.median}} only") == []


@pytest.fixture
def calls(home: Path, snapshot: Manifest, ledger: Ledger) -> dict[str, int]:
    with EvaluatorClient(home, snapshot.id, 7) as client:
        return harvester.gather(ledger, "r1", client)


def test_harvester_accepts_cited_briefs_and_rejects_invented_numbers(
    ledger: Ledger, calls: dict[str, int]
) -> None:
    auto = calls["return_autocorrelation"]
    good = f"One-day returns reverse (median {ref(auto, 'result.1d.median')}) across A01 to A06."
    obs = [harvester.Observation(text=good, cites=[auto])] * 3
    assert harvester.check(harvester.HarvestBrief(observations=obs), ledger, calls) == []
    bad = [
        harvester.Observation(text="Median autocorrelation is 0.08 for most assets.", cites=[auto]),
        harvester.Observation(text=good, cites=[999]),
        harvester.Observation(text=good, cites=[calls["volume_profile"]]),
    ]
    errors = harvester.check(harvester.HarvestBrief(observations=bad), ledger, calls)
    assert any("'0.08'" in e for e in errors)
    assert any("unknown event 999" in e for e in errors)
    assert any(f"add [{auto}]" in e for e in errors)
    assert harvester.check(harvester.fallback(ledger, calls), ledger, calls) == []


def test_harvester_repairs_malformed_references_instead_of_crashing(
    ledger: Ledger, calls: dict[str, int]
) -> None:
    from recon.config import Brief

    auto = calls["return_autocorrelation"]
    for body in ("20d.max", "20d:result", "²:result.1d.median", f"{auto}:result.1d.²"):
        text = f"The highest reading was {{{{ref:{body}}}}} across A01 to A06."
        obs = [harvester.Observation(text=text, cites=[auto])] * 3
        assert harvester.check(harvester.HarvestBrief(observations=obs), ledger, calls), body

    good = f"One-day returns reverse (median {ref(auto, 'result.1d.median')}) across A01 to A06."
    reply = {"observations": [{"text": good, "cites": [auto]}] * 3}
    broken = {"observations": [{"text": "Peak was {{ref:20d.max}} for A01.", "cites": [auto]}] * 3}
    provider = ScriptedProvider(replies=[json.dumps(broken), json.dumps(reply)])
    outcome = harvester.harvest(agent_context(ledger, provider), calls, Brief())
    assert not outcome.fallback and outcome.attempts == 2


@pytest.mark.parametrize("garbage", GARBLED)
def test_harvester_falls_back_on_garbage(
    ledger: Ledger, calls: dict[str, int], garbage: str
) -> None:
    from recon.config import Brief

    outcome = harvester.harvest(
        agent_context(ledger, ScriptedProvider(replies=[garbage])), calls, Brief()
    )
    assert outcome.fallback
    assert harvester.check(outcome.value, ledger, calls) == []


def proposal(**fields: Any) -> quant.QuantProposal:
    base = {"action": "propose", "family": "trend", "thesis": "Trends persist in this universe."}
    return quant.QuantProposal.model_validate(
        base | {"strategy": quant.TEMPLATES["trend"]} | fields
    )


def test_every_family_template_compiles() -> None:
    for family, template in quant.TEMPLATES.items():
        assert compile_strategy(template, LABELS).strategy.family == family


def test_quant_checks_family_language_and_answers() -> None:
    first = quant.QuantInput(
        labels=LABELS, allowed=["trend", "breakout"], resting=["breakout"], brief=[]
    )
    assert quant.check(proposal(), first) == []
    assert quant.check(proposal(action="decline", strategy=None), first) == []
    assert "family: choose one of ['trend']" in quant.check(
        proposal(family="breakout", strategy=quant.TEMPLATES["breakout"]), first
    )
    broken = proposal(
        strategy={
            "entry": {"op": "gt", "left": {"ind": "sma", "window": 20}, "right": 50},
            "max_holding_days": 5,
        }
    )
    assert any(
        e.startswith("strategy.entry") and "price level" in e for e in quant.check(broken, first)
    )

    objection = Objection(code="deep_drawdown", severity="high", message="too deep")
    previous = quant.Previous(
        compile_strategy(quant.TEMPLATES["trend"], LABELS), "t", "r", [], [objection]
    )
    revision = quant.QuantInput(
        labels=LABELS, allowed=["trend"], resting=[], brief=[], previous=previous
    )
    assert any("missing ['deep_drawdown']" in e for e in quant.check(proposal(), revision))
    answered = proposal(responses=[{"code": "deep_drawdown", "response": "Added a stop."}])
    assert quant.check(answered, revision) == []


def test_quant_fallbacks_use_a_template_then_withdraw(ledger: Ledger) -> None:
    first = quant.QuantInput(labels=LABELS, allowed=["breakout", "trend"], resting=[], brief=[])
    outcome = quant.propose(agent_context(ledger, ScriptedProvider(replies=["{}"])), first)
    assert outcome.fallback and outcome.value.family == "breakout"
    assert quant.check(outcome.value, first) == []
    previous = quant.Previous(compile_strategy(quant.TEMPLATES["trend"], LABELS), "t", "r", [], [])
    later = quant.QuantInput(
        labels=LABELS, allowed=["trend"], resting=[], brief=[], previous=previous
    )
    assert quant.fallback(later).action == "decline"
    assert quant.fallback(quant.QuantInput(LABELS, ["trend"], ["trend"], [])).action == "decline"


@pytest.fixture
def backtest(ledger: Ledger) -> int:
    payload = {
        "snapshot": "s",
        "key": "k1",
        "fingerprint": "k1",
        "skeleton": "sk",
        "result": report(),
    }
    return ledger.append("r1", "backtest", payload).seq


def review(ledger: Ledger, replies: list[object]) -> tuple[list[Objection], bool, Any]:
    compiled = compile_strategy(quant.TEMPLATES["trend"], LABELS)
    automatic = [Objection(code="deep_drawdown", severity="high", message="too deep")]
    ctx = agent_context(ledger, ScriptedProvider(replies=replies))
    seq = next(ledger.events("r1", "backtest")).seq
    return risk_manager.review(
        ctx, compiled, "t", seq, {"passed": True, "reasons": []}, automatic, 1
    )


def test_risk_manager_adds_cited_judgement_objections_and_veto(
    ledger: Ledger, backtest: int
) -> None:
    message = f"Sharpe of {ref(backtest, 'result.metrics.sharpe')} rests on one regime."
    reply = {
        "objections": [
            {
                "code": "regime_dependence",
                "severity": "high",
                "message": message,
                "evidence_ref": backtest,
            }
        ],
        "veto": True,
        "veto_reason": "The edge depends on a single regime.",
    }
    objections, veto, outcome = review(ledger, [reply])
    assert not outcome.fallback and veto
    assert objections == [
        Objection(
            code="regime_dependence",
            severity="high",
            message=message,
            source="judgement",
            evidence_ref=backtest,
        )
    ]


def test_risk_manager_rejects_uncited_or_repeated_objections(ledger: Ledger, backtest: int) -> None:
    bad = risk_manager.RiskReview.model_validate(
        {
            "objections": [
                {
                    "code": "deep_drawdown",
                    "severity": "low",
                    "message": "Drawdown is bad.",
                    "evidence_ref": backtest,
                },
                {
                    "code": "tail_risk",
                    "severity": "low",
                    "message": "Loses 12.5% in a crash.",
                    "evidence_ref": 999,
                },
            ],
            "veto": True,
        }
    )
    ctx = agent_context(ledger, ScriptedProvider(replies=[]))
    automatic = [Objection(code="deep_drawdown", severity="high", message="too deep")]
    errors = risk_manager.check(bad, ctx, {backtest}, automatic)
    assert any("already raised automatically" in e for e in errors)
    assert any("must be one of" in e for e in errors)
    assert any("'12.5%'" in e for e in errors)
    assert any("veto_reason" in e for e in errors)


@pytest.mark.parametrize("garbage", GARBLED[:3])
def test_risk_manager_falls_back_to_automatic_checks_only(
    ledger: Ledger, backtest: int, garbage: str
) -> None:
    objections, veto, outcome = review(ledger, [garbage])
    assert outcome.fallback and objections == [] and not veto


@pytest.fixture
def facts(ledger: Ledger, backtest: int) -> int:
    gate = {
        "passed": True,
        "checks": [{"name": "enough_trades", "passed": True}],
        "deflated_sharpe": {"probability": 0.99},
        "reality_check": {"p_value": 0.01},
    }
    objections = [{"code": "concentrated", "severity": "medium"}]
    assessment = {
        "key": "k1",
        "gate": gate,
        "objections": objections,
        "decision": {"action": "approve"},
    }
    ledger.append("r1", "assessment", assessment)
    ledger.append("r1", "attempt", {"key": "k1"})
    ledger.append("r1", "holdout_verdict", {"key": "k1", "verdict": "pass"})
    return reporter.report_facts(ledger, "r1")


def test_report_facts_count_the_run(ledger: Ledger, facts: int) -> None:
    payload = ledger.event(facts).payload
    assert payload["counts"] | {} == {
        "attempts": 1,
        "compile_failures": 0,
        "judged": 1,
        "approved": 1,
        "holdout_passed": 1,
        "holdout_failed": 0,
    }
    assert payload["failures"] == {"objection_concentrated": 1}
    assert payload["candidates"][0]["holdout"] == "pass"


def test_reporter_may_not_type_digits(ledger: Ledger, facts: int, backtest: int) -> None:
    summary = f"We tried {ref(facts, 'counts.attempts')} strategies."
    sharpe, trades = ref(backtest, "result.metrics.sharpe"), ref(backtest, "result.trades.count")
    narrative = f"{{{{rule:k1}}}} earned {sharpe} over {trades} trades."
    good = reporter.MemoDraft(
        summary=summary,
        candidates=[{"key": "k1", "narrative": narrative}],
        rejected="Nothing else held up.",
    )
    assert reporter.check(good, ledger, facts) == []
    false_claim = (
        f"{{{{cmp:{backtest}:result.metrics.sharpe|lt|{backtest}:result.benchmark.sharpe}}}}"
    )
    bad = reporter.MemoDraft(
        summary="We tried sixty strategies.",
        candidates=[
            {"key": "k1", "narrative": f"Survives 3x costs and is {false_claim} buy-and-hold."}
        ],
        rejected="Nothing else held up.",
    )
    errors = reporter.check(bad, ledger, facts)
    assert any("no digits" in e for e in errors)
    assert any("is false" in e for e in errors)
    assert any(e.startswith("summary: cite") for e in errors)
    assert reporter.check(
        reporter.MemoDraft(summary=summary, rejected="Nothing held."), ledger, facts
    )
    assert reporter.check(reporter.fallback(ledger, facts), ledger, facts) == []


@pytest.mark.parametrize("garbage", GARBLED)
def test_reporter_falls_back_to_template(ledger: Ledger, facts: int, garbage: str) -> None:
    outcome = reporter.report(agent_context(ledger, ScriptedProvider(replies=[garbage])), facts)
    assert outcome.fallback
    assert "above" in render(outcome.value.candidates[0].narrative, ledger)
