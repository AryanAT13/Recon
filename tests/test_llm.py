import json
from pathlib import Path

import httpx
import pytest
from conftest import MODEL_CONFIG, ScriptedProvider, scripted_router
from google.genai import errors

from recon.llm.cassette import Cassette, CassetteMiss
from recon.llm.providers import (
    OpenAICompatProvider,
    ProviderError,
    ProviderRejected,
    QuotaExhausted,
    RateLimited,
    Request,
    classify_gemini,
)
from recon.llm.router import BudgetExhausted, Meter, ModelRouter, ModelUnavailable

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
OK = {"ok": True}


def ask(router: ModelRouter, prompt: str = "hello") -> str:
    return router.generate("You are a test.", prompt, SCHEMA).text


def test_live_calls_are_paced_per_provider() -> None:
    now, waits = [100.0], []
    config = MODEL_CONFIG.model_copy(update={"min_interval_s": {"gemini": 4.5}, "backup": None})
    router = ModelRouter(
        config,
        Cassette(None, "live"),
        providers={"gemini": ScriptedProvider(replies=[OK])},
        clock=lambda: now[0],
        sleep=lambda s: (waits.append(s), now.__setitem__(0, now[0] + s)),
    )
    ask(router)
    now[0] += 1.0
    ask(router)
    assert waits == [pytest.approx(3.5)]


def test_rate_limits_wait_as_told_then_succeed() -> None:
    waits: list[float] = []
    provider = ScriptedProvider(replies=[RateLimited("slow down", retry_after=17), OK])
    router = scripted_router(provider)
    router.sleep = waits.append
    reply = router.generate("s", "p", SCHEMA)
    assert (reply.attempts, reply.failover, waits) == (2, False, [17])


def test_persistent_failure_and_daily_quota_fail_over_to_backup() -> None:
    primary = ScriptedProvider(replies=[ProviderError("504")])
    backup = ScriptedProvider("cloudflare", replies=[OK])
    router = scripted_router(primary, backup)
    reply = router.generate("s", "p", SCHEMA)
    assert (reply.profile, reply.failover) == ("spare", True)
    assert len(primary.requests) == 2

    primary = ScriptedProvider(replies=[QuotaExhausted("per day")])
    router = scripted_router(primary, backup)
    ask(router)
    ask(router)
    assert len(primary.requests) == 1


def test_unusable_models_and_spent_budgets_never_call_out() -> None:
    rejected = scripted_router(ScriptedProvider(replies=[ProviderRejected("bad model")]))
    with pytest.raises(ModelUnavailable, match="bad model"):
        ask(rejected)
    provider = ScriptedProvider(replies=[OK])
    router = scripted_router(provider)
    router.meter = Meter(max_calls=1)
    ask(router)
    with pytest.raises(BudgetExhausted):
        ask(router, "again")
    assert len(provider.requests) == 1


def test_cassettes_record_then_replay_without_calls(tmp_path: Path) -> None:
    provider = ScriptedProvider(replies=["first", "second", "other"])
    recorder = scripted_router(provider, cassette=Cassette(tmp_path, "record"))
    assert [ask(recorder), ask(recorder), ask(recorder, "different")] == [
        "first",
        "second",
        "other",
    ]

    silent = ScriptedProvider(replies=[ProviderRejected("must not be called")])
    player = scripted_router(silent, cassette=Cassette(tmp_path, "replay"))
    assert [ask(player), ask(player), ask(player, "different")] == ["first", "second", "other"]
    with pytest.raises(CassetteMiss):
        ask(player, "never recorded")
    assert silent.requests == []


def test_auto_mode_records_once_then_reuses(tmp_path: Path) -> None:
    provider = ScriptedProvider(replies=["fresh"])
    ask(scripted_router(provider, cassette=Cassette(tmp_path, "auto")))
    again = scripted_router(provider, cassette=Cassette(tmp_path, "auto"))
    assert again.generate("You are a test.", "hello", SCHEMA).source == "cassette"
    assert len(provider.requests) == 1


def test_replays_repeat_recorded_outages_and_spend_the_same_budget(tmp_path: Path) -> None:
    down = ScriptedProvider(replies=[ProviderRejected("schema too large")])
    recorder = scripted_router(down, cassette=Cassette(tmp_path, "record"))
    with pytest.raises(ModelUnavailable, match="schema too large"):
        recorder.generate("You are a test.", "hello", SCHEMA)

    silent = ScriptedProvider(replies=[ProviderRejected("must not be called")])
    player = scripted_router(silent, cassette=Cassette(tmp_path, "replay"))
    with pytest.raises(ModelUnavailable, match="schema too large"):
        player.generate("You are a test.", "hello", SCHEMA)
    assert silent.requests == []

    up = ScriptedProvider(replies=[{"ok": True}])
    scripted_router(up, cassette=Cassette(tmp_path, "record")).generate(
        "You are a test.", "hi", SCHEMA
    )
    budgeted = scripted_router(silent, cassette=Cassette(tmp_path, "replay"))
    budgeted.meter = Meter(max_calls=1)
    budgeted.generate("You are a test.", "hi", SCHEMA)
    with pytest.raises(BudgetExhausted):
        budgeted.generate("You are a test.", "hi", SCHEMA)


def test_gemini_errors_are_classified() -> None:
    def error(code: int, **detail: object) -> errors.APIError:
        body = {"error": {"code": code, "message": "m", "status": "S", "details": [detail]}}
        return errors.APIError(code, body)

    daily = classify_gemini(error(429, quotaId="GenerateRequestsPerDayPerProjectPerModel-FreeTier"))
    minute = classify_gemini(error(429, retryDelay="17s"))
    assert isinstance(daily, QuotaExhausted)
    assert isinstance(minute, RateLimited) and minute.retry_after == 17
    assert type(classify_gemini(error(504))) is ProviderError
    assert isinstance(classify_gemini(error(404)), ProviderRejected)


def cloudflare(
    status: int, body: object, headers: dict[str, str] | None = None
) -> OpenAICompatProvider:
    def handle(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        assert sent["response_format"]["json_schema"]["schema"] == SCHEMA
        return httpx.Response(status, json=body, headers=headers)

    return OpenAICompatProvider(
        "cloudflare", "https://cf.test/v1", "token", 5, httpx.MockTransport(handle)
    )


def test_openai_compatible_provider_parses_and_classifies() -> None:
    request = Request("s", "p", SCHEMA, 0.2, 100)
    ok = {
        "choices": [{"message": {"content": '{"ok": true}'}}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    }
    completion = cloudflare(200, ok).complete("m", request)
    assert (completion.text, completion.input_tokens, completion.output_tokens) == (
        '{"ok": true}',
        7,
        3,
    )
    with pytest.raises(RateLimited) as limited:
        cloudflare(429, {}, {"retry-after": "3"}).complete("m", request)
    assert limited.value.retry_after == 3
    daily = {"errors": [{"message": "you have used up your daily free allocation", "code": 4006}]}
    with pytest.raises(QuotaExhausted):
        cloudflare(429, daily).complete("m", request)
    with pytest.raises(ProviderError):
        cloudflare(503, {}).complete("m", request)
    with pytest.raises(ProviderRejected):
        cloudflare(410, {"errors": [{"message": "deprecated"}]}).complete("m", request)


def test_profile_options_reach_the_request_and_the_cassette_key() -> None:
    sent: list[dict[str, object]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    provider = OpenAICompatProvider(
        "cloudflare", "https://cf.test/v1", "t", 5, httpx.MockTransport(handle)
    )
    quiet = {"chat_template_kwargs": {"enable_thinking": False}}
    provider.complete("m", Request("s", "p", SCHEMA, 0.2, 100, quiet))
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}
    plain, tuned = Request("s", "p", SCHEMA, 0.2, 100), Request("s", "p", SCHEMA, 0.2, 100, quiet)
    assert Cassette.key("cloudflare", "m", plain) != Cassette.key("cloudflare", "m", tuned)
