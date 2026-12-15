"""Groq provider (primary). Uses the official `groq` SDK with its own retries turned off."""

from __future__ import annotations

import groq

from datapilot.config import ModelsConfig
from datapilot.llm.base import LLMError, LLMProvider, Message, ModelRole, RetryableLLMError


def _retry_after(exc: groq.APIStatusError) -> float | None:
    value = exc.response.headers.get("retry-after") if exc.response is not None else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


class GroqProvider(LLMProvider):
    """Chat completions against Groq. Retries, throttling and caching live in LLMClient."""

    name = "groq"

    def __init__(self, api_key: str | None, models: ModelsConfig, timeout_s: float) -> None:
        self._api_key = api_key
        self._models = models
        self._timeout_s = timeout_s
        self._client: groq.Groq | None = None

    def model_for(self, role: ModelRole) -> str:
        return getattr(self._models, role)

    def _get_client(self) -> groq.Groq:
        if not self._api_key:
            raise LLMError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your key "
                "(free at https://console.groq.com/keys), or enable Ollama in config.yaml."
            )
        if self._client is None:
            self._client = groq.Groq(api_key=self._api_key, timeout=self._timeout_s, max_retries=0)
        return self._client

    def complete(
        self,
        *,
        model: str,
        messages: list[Message],
        json_mode: bool,
        temperature: float,
        max_tokens: int,
    ) -> str:
        client = self._get_client()
        kwargs: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            response = client.chat.completions.create(**kwargs)
        except groq.RateLimitError as exc:
            raise RetryableLLMError(f"Groq rate limit (429): {exc}", _retry_after(exc)) from exc
        except (groq.APITimeoutError, groq.APIConnectionError) as exc:
            raise RetryableLLMError(f"Groq connection problem: {exc}") from exc
        except groq.InternalServerError as exc:
            raise RetryableLLMError(f"Groq server error: {exc}") from exc
        except groq.AuthenticationError as exc:
            raise LLMError("Groq rejected the API key. Check GROQ_API_KEY in .env.") from exc
        except groq.NotFoundError as exc:
            raise LLMError(
                f"Groq model '{model}' was not found. Model names change: check "
                "https://console.groq.com/docs/models and update config.yaml."
            ) from exc
        except groq.APIStatusError as exc:
            raise LLMError(f"Groq request failed ({exc.status_code}): {exc}") from exc

        content = response.choices[0].message.content if response.choices else None
        if not content:
            raise RetryableLLMError("Groq returned an empty reply")
        return content
