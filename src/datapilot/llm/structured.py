"""Structured output: ask for JSON, validate with Pydantic, retry with the error fed back."""

from __future__ import annotations

import json
import logging
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from datapilot.llm.base import CallBudget, Message, ModelRole, StructuredOutputError
from datapilot.llm.client import LLMClient

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> object:
    """Parse the first JSON object in `text`, tolerating code fences and surrounding prose."""
    candidates = [text.strip()]
    candidates += [m.strip() for m in _FENCE.findall(text)]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    raise ValueError("reply is not valid JSON")


class StructuredLLM:
    """Gets a validated Pydantic model out of an LLM, re-asking on parse or validation errors."""

    def __init__(self, client: LLMClient, max_parse_retries: int) -> None:
        self.client = client
        self.max_parse_retries = max_parse_retries

    def generate(
        self,
        schema: type[T],
        messages: list[Message],
        *,
        role: ModelRole,
        budget: CallBudget,
    ) -> T:
        """Return an instance of `schema` built from the model's JSON reply."""
        conversation = list(messages)
        last_error = ""
        for attempt in range(self.max_parse_retries + 1):
            text = self.client.complete(conversation, role=role, budget=budget, json_mode=True)
            try:
                return schema.model_validate(extract_json(text))
            except (ValueError, ValidationError) as exc:
                last_error = _short_error(exc)
                logger.info(
                    "%s parse failed (attempt %d): %s", schema.__name__, attempt + 1, last_error
                )
                conversation = [
                    *conversation,
                    {"role": "assistant", "content": text[:4000]},
                    {
                        "role": "user",
                        "content": (
                            f"Your reply could not be used: {last_error}\n"
                            "Reply again with ONLY one JSON object in the required format."
                        ),
                    },
                ]
        raise StructuredOutputError(
            f"No valid {schema.__name__} after {self.max_parse_retries + 1} tries: {last_error}"
        )


def _short_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        parts = [
            f"{'.'.join(str(p) for p in e['loc']) or 'root'}: {e['msg']}" for e in exc.errors()
        ]
        return "; ".join(parts)[:800]
    return str(exc)[:800]
