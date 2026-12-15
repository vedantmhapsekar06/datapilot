"""Analyst agent: Plan + profile -> pandas code that follows the code contract."""

from __future__ import annotations

from datapilot.agents.common import extract_code, render_profile
from datapilot.llm import CallBudget, LLMClient, Message
from datapilot.prompts import load_prompt
from datapilot.schemas import DataProfile, Plan


class Analyst:
    """Writes primary solutions, repairs them from feedback, and writes cross-check solutions."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def write_code(
        self,
        plan: Plan,
        profile: DataProfile,
        budget: CallBudget,
        *,
        cross_check: bool = False,
        previous_code: str | None = None,
        feedback: str | None = None,
    ) -> str:
        """Return code only. With `feedback`, repair `previous_code` using the real error."""
        system = load_prompt("analyst")
        if cross_check:
            system += "\n\n" + load_prompt("cross_check")
        user = (
            f"Data profile:\n{render_profile(profile)}\n\n"
            f"Plan (JSON):\n{plan.model_dump_json(indent=2)}"
        )
        if feedback:
            if previous_code:
                user += f"\n\nYour previous code:\n```python\n{previous_code}\n```"
            user += (
                f"\n\nIt failed verification:\n{feedback}\n\n"
                "Fix the problem and return the COMPLETE corrected code in one ```python block."
            )
        messages: list[Message] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        text = self.llm.complete(messages, role="reasoning", budget=budget)
        return extract_code(text)
