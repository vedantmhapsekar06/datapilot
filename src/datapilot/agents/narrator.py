"""Narrator: words the final answer from `result`, re-trying until every number is grounded."""

from __future__ import annotations

import json
import logging

from datapilot.agents.verifier import grounding_check
from datapilot.llm import CallBudget, LLMClient, Message
from datapilot.prompts import load_prompt
from datapilot.schemas import CheckResult, DataProfile, ResultKind

logger = logging.getLogger(__name__)

_MAX_RESULT_CHARS = 3000


class Narrator:
    """Produces a grounded natural-language answer, falling back to a template if needed."""

    def __init__(self, llm: LLMClient, rel_tol: float, retries: int) -> None:
        self.llm = llm
        self.rel_tol = rel_tol
        self.retries = retries

    def narrate(
        self,
        question: str,
        kind: ResultKind,
        result: object,
        profile: DataProfile,
        budget: CallBudget,
    ) -> tuple[str, CheckResult]:
        """Return (answer, grounding CheckResult)."""
        result_text = json.dumps(result, default=str)
        if len(result_text) > _MAX_RESULT_CHARS:
            result_text = result_text[:_MAX_RESULT_CHARS] + " ...(truncated)"
        user = f"Question: {question}\nResult ({kind}): {result_text}"
        messages: list[Message] = [
            {"role": "system", "content": load_prompt("narrator")},
            {"role": "user", "content": user},
        ]
        rejected: list[str] = []
        for _ in range(self.retries + 1):
            answer = self.llm.complete(messages, role="fast", budget=budget).strip()
            check = grounding_check(answer, kind, result, question, profile, self.rel_tol)
            if check.passed:
                if rejected:
                    check.message = f"grounded after {len(rejected)} re-wording(s)"
                return answer, check
            rejected.append(check.message)
            messages = [
                *messages,
                {"role": "assistant", "content": answer},
                {
                    "role": "user",
                    "content": f"Rejected: {check.message}. Rewrite the answer using only "
                    "numbers that appear in the result.",
                },
            ]

        answer = template_answer(kind, result)
        check = grounding_check(answer, kind, result, question, profile, self.rel_tol)
        check.message = (
            "LLM wording was not grounded "
            f"({'; '.join(rejected)}); used template wording built from the result"
        )
        logger.info("Narrator fell back to template wording")
        return answer, check


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def template_answer(kind: ResultKind, result: object) -> str:
    """A deterministic answer built only from `result`, grounded by construction."""
    if kind is ResultKind.SCALAR:
        return f"The answer is {_fmt(result)}."
    if kind is ResultKind.STRING:
        return f"The answer is: {result}"
    if kind is ResultKind.DATAFRAME and isinstance(result, dict):
        n = result.get("n_rows", 0)
        if n == 1 and result.get("data"):
            row = ", ".join(
                f"{c} = {_fmt(v)}"
                for c, v in zip(result["columns"], result["data"][0], strict=False)
            )
            return f"The result is: {row}."
        return f"The result is a table with {n} rows, shown below."
    if kind is ResultKind.LIST and isinstance(result, list):
        preview = ", ".join(_fmt(v) for v in result[:5])
        more = " and more" if len(result) > 5 else ""
        return f"The result has {len(result)} items: {preview}{more}."
    if kind is ResultKind.DICT and isinstance(result, dict):
        preview = "; ".join(f"{k}: {_fmt(v)}" for k, v in list(result.items())[:5])
        return f"The result is {preview}."
    return "The analysis produced no value."
