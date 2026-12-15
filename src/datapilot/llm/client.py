"""LLMClient: the single entry point for every LLM call.

Order of operations for one call:
cache lookup -> budget charge -> throttle -> provider call -> backoff+jitter retries on
429/5xx/timeouts -> fallback provider (if configured) -> cache store.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from collections.abc import Callable

from datapilot.config import LLMConfig
from datapilot.llm.base import (
    CallBudget,
    LLMError,
    LLMProvider,
    LLMUnavailableError,
    Message,
    ModelRole,
    RetryableLLMError,
)
from datapilot.llm.cache import ResponseCache, cache_key

logger = logging.getLogger(__name__)


class RateLimiter:
    """Spaces requests evenly so we stay under a requests-per-minute limit. Thread-safe."""

    def __init__(
        self,
        requests_per_minute: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._interval = 60.0 / requests_per_minute
        self._clock = clock
        self._sleep = sleep
        self._next_slot = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        """Block until the next request slot is free."""
        with self._lock:
            now = self._clock()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self._interval
        delay = slot - now
        if delay > 0:
            self._sleep(delay)


class LLMClient:
    """Wraps a primary provider (and optional fallback) with the free-tier protections."""

    def __init__(
        self,
        config: LLMConfig,
        primary: LLMProvider,
        fallback: LLMProvider | None = None,
        cache: ResponseCache | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self.config = config
        self.primary = primary
        self.fallback = fallback
        self.cache = cache
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._limiters = {
            id(p): RateLimiter(config.rate_limit.requests_per_minute, sleep=sleep)
            for p in (primary, fallback)
            if p is not None
        }

    def complete(
        self,
        messages: list[Message],
        *,
        role: ModelRole,
        budget: CallBudget,
        json_mode: bool = False,
    ) -> str:
        """Return the model's reply text for `messages`, using the model mapped to `role`."""
        providers = [p for p in (self.primary, self.fallback) if p is not None]
        last_error: Exception | None = None
        for provider in providers:
            model = provider.model_for(role)
            key = cache_key(
                provider=provider.name,
                model=model,
                messages=messages,
                json_mode=json_mode,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            if self.cache is not None:
                cached = self.cache.get(key)
                if cached is not None:
                    budget.cache_hits += 1
                    logger.debug("LLM cache hit (%s, %s)", provider.name, model)
                    return cached

            budget.charge(role)
            try:
                text = self._call_with_retries(provider, model, messages, json_mode)
            except RetryableLLMError as exc:
                last_error = exc
                logger.warning("%s exhausted after retries: %s", provider.name, exc)
                continue  # try the fallback provider
            except LLMError as exc:
                if provider is self.primary and self.fallback is not None:
                    last_error = exc
                    logger.warning("%s failed, trying fallback: %s", provider.name, exc)
                    continue
                raise
            if self.cache is not None:
                self.cache.set(key, model, text)
            return text

        hint = (
            "Enable Ollama in config.yaml (ollama.enabled: true) as a local fallback, "
            "or wait for the Groq limit to reset."
            if self.fallback is None
            else "Both Groq and the Ollama fallback failed."
        )
        raise LLMUnavailableError(f"LLM unavailable: {last_error}. {hint}")

    def _call_with_retries(
        self, provider: LLMProvider, model: str, messages: list[Message], json_mode: bool
    ) -> str:
        rl = self.config.rate_limit
        for attempt in range(rl.max_retries + 1):
            self._limiters[id(provider)].wait()
            started = time.perf_counter()
            try:
                text = provider.complete(
                    model=model,
                    messages=messages,
                    json_mode=json_mode,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                )
            except RetryableLLMError as exc:
                if attempt == rl.max_retries:
                    raise
                delay = self._backoff_delay(attempt, exc.retry_after)
                logger.warning(
                    "%s call failed (%s); retry %d/%d in %.1fs",
                    provider.name,
                    exc,
                    attempt + 1,
                    rl.max_retries,
                    delay,
                )
                self._sleep(delay)
                continue
            except LLMError:
                raise
            logger.info(
                "LLM call ok: provider=%s model=%s json=%s %.0fms",
                provider.name,
                model,
                json_mode,
                (time.perf_counter() - started) * 1000,
            )
            return text
        raise AssertionError("unreachable")  # pragma: no cover

    def _backoff_delay(self, attempt: int, retry_after: float | None) -> float:
        """Exponential backoff with full jitter, never shorter than the server's retry-after."""
        rl = self.config.rate_limit
        ceiling = min(rl.backoff_max_s, rl.backoff_base_s * (2**attempt))
        delay = self._rng.uniform(ceiling / 2, ceiling)
        if retry_after is not None:
            delay = max(delay, min(retry_after, rl.backoff_max_s))
        return delay
