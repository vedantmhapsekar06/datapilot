"""Ollama provider (local fallback) over its HTTP API."""

from __future__ import annotations

import httpx

from datapilot.config import ModelsConfig
from datapilot.llm.base import LLMError, LLMProvider, Message, ModelRole, RetryableLLMError


class OllamaProvider(LLMProvider):
    """Chat completions against a local Ollama server (`ollama serve`)."""

    name = "ollama"

    def __init__(self, base_url: str, models: ModelsConfig, timeout_s: float) -> None:
        self._base_url = base_url.rstrip("/")
        self._models = models
        self._timeout_s = timeout_s

    def model_for(self, role: ModelRole) -> str:
        return getattr(self._models, role)

    def complete(
        self,
        *,
        model: str,
        messages: list[Message],
        json_mode: bool,
        temperature: float,
        max_tokens: int,
    ) -> str:
        body: dict = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if json_mode:
            body["format"] = "json"
        try:
            response = httpx.post(f"{self._base_url}/api/chat", json=body, timeout=self._timeout_s)
        except httpx.ConnectError as exc:
            raise LLMError(
                f"Ollama is not reachable at {self._base_url}. Start it with `ollama serve`."
            ) from exc
        except httpx.TimeoutException as exc:
            raise RetryableLLMError(f"Ollama timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc

        if response.status_code >= 500:
            raise RetryableLLMError(f"Ollama server error {response.status_code}")
        if response.status_code == 404:
            raise LLMError(f"Ollama model '{model}' is not pulled. Run `ollama pull {model}`.")
        if response.status_code >= 400:
            raise LLMError(f"Ollama request failed ({response.status_code}): {response.text[:300]}")

        try:
            content = response.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMError("Ollama returned an unexpected response shape") from exc
        if not content:
            raise RetryableLLMError("Ollama returned an empty reply")
        return content
