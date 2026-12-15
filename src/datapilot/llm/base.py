"""Provider interface and the errors every LLM backend raises."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal, TypedDict

from datapilot import DataPilotError

ModelRole = Literal["reasoning", "fast"]


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMError(DataPilotError):
    """A provider failed in a way retrying will not fix (bad key, bad request, unreachable)."""


class RetryableLLMError(LLMError):
    """A provider failed in a way a retry may fix (429, 5xx, timeout)."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class LLMUnavailableError(LLMError):
    """Every configured provider is exhausted or unreachable."""


class BudgetExceededError(LLMError):
    """The per-run LLM call budget is spent."""


class StructuredOutputError(LLMError):
    """The model never produced output that validates against the expected schema."""


@dataclass
class CallBudget:
    """Counts LLM calls for one run and enforces `llm.budget.max_calls_per_run`."""

    max_calls: int
    calls: int = 0
    cache_hits: int = 0
    by_role: dict[str, int] = field(default_factory=dict)

    def charge(self, role: str) -> None:
        """Record one uncached call, raising BudgetExceededError if the cap is reached."""
        if self.calls >= self.max_calls:
            raise BudgetExceededError(
                f"LLM call budget of {self.max_calls} per question is spent "
                "(llm.budget.max_calls_per_run)."
            )
        self.calls += 1
        self.by_role[role] = self.by_role.get(role, 0) + 1


class LLMProvider(ABC):
    """One LLM backend. Implementations do a single request: no retries, no caching."""

    name: str

    @abstractmethod
    def complete(
        self,
        *,
        model: str,
        messages: list[Message],
        json_mode: bool,
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Return the assistant's reply text, or raise LLMError / RetryableLLMError."""

    @abstractmethod
    def model_for(self, role: ModelRole) -> str:
        """Return this provider's model name for a role."""
