"""LLM layer: client retries/backoff/fallback/budget, cache, structured output. All mocked."""

import random

import pytest

from datapilot.llm import (
    BudgetExceededError,
    CallBudget,
    LLMClient,
    LLMError,
    LLMProvider,
    LLMUnavailableError,
    ResponseCache,
    RetryableLLMError,
    StructuredLLM,
    StructuredOutputError,
    extract_json,
)
from datapilot.llm.client import RateLimiter
from datapilot.schemas import Plan

MESSAGES = [{"role": "user", "content": "hi"}]


class FakeProvider(LLMProvider):
    """Replies from a list; an Exception item is raised instead of returned."""

    def __init__(self, replies, name="fake"):
        self.replies = list(replies)
        self.name = name
        self.calls = 0

    def model_for(self, role):
        return f"{self.name}-{role}"

    def complete(self, *, model, messages, json_mode, temperature, max_tokens):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _client(settings, primary, fallback=None, cache=None, sleeps=None):
    sleeps = sleeps if sleeps is not None else []
    return LLMClient(
        settings.llm, primary, fallback, cache, sleep=sleeps.append, rng=random.Random(0)
    )


def _budget(n=10):
    return CallBudget(max_calls=n)


def test_retries_on_429_then_succeeds(settings):
    sleeps = []
    provider = FakeProvider([RetryableLLMError("429", retry_after=None), "ok"])
    text = _client(settings, provider, sleeps=sleeps).complete(
        MESSAGES, role="fast", budget=_budget()
    )
    assert text == "ok" and provider.calls == 2
    assert len(sleeps) >= 1  # backed off


def test_backoff_respects_retry_after_and_grows(settings):
    client = _client(settings, FakeProvider([]))
    rl = settings.llm.rate_limit
    d0 = client._backoff_delay(0, None)
    assert rl.backoff_base_s / 2 <= d0 <= rl.backoff_base_s
    assert client._backoff_delay(0, retry_after=1.0) >= min(1.0, rl.backoff_max_s)
    assert client._backoff_delay(10, None) <= rl.backoff_max_s


def test_fallback_after_retries_exhausted(settings):
    retries = settings.llm.rate_limit.max_retries
    primary = FakeProvider([RetryableLLMError("429")] * (retries + 1), name="groq")
    fallback = FakeProvider(["from ollama"], name="ollama")
    budget = _budget()
    text = _client(settings, primary, fallback).complete(MESSAGES, role="fast", budget=budget)
    assert text == "from ollama"
    assert primary.calls == retries + 1 and fallback.calls == 1
    assert budget.calls == 2  # one logical call per provider


def test_no_fallback_gives_clear_error(settings):
    retries = settings.llm.rate_limit.max_retries
    primary = FakeProvider([RetryableLLMError("429")] * (retries + 1))
    with pytest.raises(LLMUnavailableError, match="Enable Ollama"):
        _client(settings, primary).complete(MESSAGES, role="fast", budget=_budget())


def test_fatal_error_is_not_retried(settings):
    primary = FakeProvider([LLMError("bad key"), "never"])
    with pytest.raises(LLMError, match="bad key"):
        _client(settings, primary).complete(MESSAGES, role="fast", budget=_budget())
    assert primary.calls == 1


def test_fatal_primary_error_uses_fallback(settings):
    primary = FakeProvider([LLMError("GROQ_API_KEY is not set")])
    fallback = FakeProvider(["local"], name="ollama")
    assert (
        _client(settings, primary, fallback).complete(MESSAGES, role="fast", budget=_budget())
        == "local"
    )


def test_budget_is_enforced(settings):
    provider = FakeProvider(["a", "b", "c"])
    client = _client(settings, provider)
    budget = _budget(2)
    client.complete(MESSAGES, role="fast", budget=budget)
    client.complete([{"role": "user", "content": "other"}], role="fast", budget=budget)
    with pytest.raises(BudgetExceededError):
        client.complete([{"role": "user", "content": "third"}], role="fast", budget=budget)


def test_cache_hit_skips_provider_and_budget(settings, tmp_path):
    cache = ResponseCache(tmp_path / "c.sqlite")
    provider = FakeProvider(["first", "second"])
    client = _client(settings, provider, cache=cache)
    budget = _budget()
    assert client.complete(MESSAGES, role="fast", budget=budget) == "first"
    assert client.complete(MESSAGES, role="fast", budget=budget) == "first"
    assert provider.calls == 1
    assert (budget.calls, budget.cache_hits) == (1, 1)
    # different model role -> different key
    assert client.complete(MESSAGES, role="reasoning", budget=budget) == "second"


def test_cache_persists_on_disk(tmp_path):
    path = tmp_path / "c.sqlite"
    ResponseCache(path).set("k", "m", "v")
    assert ResponseCache(path).get("k") == "v"
    assert ResponseCache(path).get("missing") is None


def test_rate_limiter_spaces_requests():
    now = [0.0]
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(60, clock=lambda: now[0], sleep=sleep)  # one per second
    limiter.wait()
    limiter.wait()
    limiter.wait()
    assert slept == [1.0, 1.0]


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1}',
        'Sure! ```json\n{"a": 1}\n```',
        'Here you go: {"a": 1} hope that helps',
    ],
)
def test_extract_json(text):
    assert extract_json(text) == {"a": 1}


def test_extract_json_failure():
    with pytest.raises(ValueError):
        extract_json("no json here")


GOOD_PLAN = (
    '{"intent": "mean", "columns_needed": ["value"], "steps": ["mean of value"],'
    ' "expected_answer_type": "number", "is_ambiguous": false, "clarifying_question": null,'
    ' "answerable": true, "unanswerable_reason": null}'
)


def test_structured_retries_with_validation_error_fed_back(settings):
    provider = FakeProvider(
        [
            "not json",
            '{"intent": "x", "is_ambiguous": true}',  # missing clarifying_question
            GOOD_PLAN,
        ]
    )
    seen = []
    original = provider.complete

    def spy(**kwargs):
        seen.append(kwargs["messages"])
        return original(**kwargs)

    provider.complete = spy
    structured = StructuredLLM(_client(settings, provider), max_parse_retries=2)
    plan = structured.generate(Plan, MESSAGES, role="reasoning", budget=_budget())
    assert plan.columns_needed == ["value"]
    assert provider.calls == 3
    assert "clarifying_question" in seen[2][-1]["content"]  # the error was fed back


def test_structured_gives_up(settings):
    provider = FakeProvider(["nope", "still nope", "never json"])
    structured = StructuredLLM(_client(settings, provider), max_parse_retries=2)
    with pytest.raises(StructuredOutputError):
        structured.generate(Plan, MESSAGES, role="reasoning", budget=_budget())


def test_groq_provider_without_key_explains(settings):
    from datapilot.llm import GroqProvider

    provider = GroqProvider(None, settings.models, 5)
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        provider.complete(
            model="m", messages=MESSAGES, json_mode=False, temperature=0, max_tokens=10
        )
