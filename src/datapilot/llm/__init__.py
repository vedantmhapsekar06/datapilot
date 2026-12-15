"""LLM layer: providers, rate limiting, caching, budgets and structured output."""

from __future__ import annotations

from datapilot.config import Settings
from datapilot.llm.base import (
    BudgetExceededError,
    CallBudget,
    LLMError,
    LLMProvider,
    LLMUnavailableError,
    Message,
    ModelRole,
    RetryableLLMError,
    StructuredOutputError,
)
from datapilot.llm.cache import ResponseCache
from datapilot.llm.client import LLMClient
from datapilot.llm.groq_provider import GroqProvider
from datapilot.llm.ollama_provider import OllamaProvider
from datapilot.llm.structured import StructuredLLM, extract_json

__all__ = [
    "BudgetExceededError",
    "CallBudget",
    "GroqProvider",
    "LLMClient",
    "LLMError",
    "LLMProvider",
    "LLMUnavailableError",
    "Message",
    "ModelRole",
    "OllamaProvider",
    "ResponseCache",
    "RetryableLLMError",
    "StructuredLLM",
    "StructuredOutputError",
    "build_llm_client",
    "extract_json",
]


def build_llm_client(settings: Settings) -> LLMClient:
    """Build the LLMClient described by config.yaml (primary, optional fallback, cache)."""
    timeout = settings.llm.request_timeout_s
    groq = GroqProvider(
        settings.groq_api_key.get_secret_value() if settings.groq_api_key else None,
        settings.models,
        timeout,
    )
    ollama = (
        OllamaProvider(settings.ollama.base_url, settings.ollama.models, timeout)
        if settings.ollama.enabled or settings.llm.primary == "ollama"
        else None
    )
    if settings.llm.primary == "ollama":
        primary, fallback = ollama, None
    else:
        primary = groq
        fallback = ollama if settings.llm.fallback == "ollama" else None
    cache = (
        ResponseCache(settings.resolve(settings.llm.cache.path))
        if settings.llm.cache.enabled
        else None
    )
    return LLMClient(settings.llm, primary, fallback, cache)
