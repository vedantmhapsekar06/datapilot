"""Planner agent: question + profile -> validated Plan."""

from __future__ import annotations

from datapilot.agents.common import render_profile
from datapilot.llm import CallBudget, StructuredLLM
from datapilot.prompts import load_prompt
from datapilot.schemas import DataProfile, Plan


class Planner:
    """Turns a question into a Plan, a clarifying question, or an 'unanswerable' verdict."""

    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    def plan(self, question: str, profile: DataProfile, budget: CallBudget) -> Plan:
        """Return a validated Plan. Raises StructuredOutputError if the model never complies."""
        messages = [
            {"role": "system", "content": load_prompt("planner")},
            {
                "role": "user",
                "content": f"Data profile:\n{render_profile(profile)}\n\nQuestion: {question}",
            },
        ]
        plan = self.llm.generate(Plan, messages, role="reasoning", budget=budget)
        return _drop_unknown_columns(plan, profile)


def _drop_unknown_columns(plan: Plan, profile: DataProfile) -> Plan:
    """Keep only real column names; the sanity check reports what the code actually uses."""
    if profile.omitted_columns:
        return plan
    known = set(profile.column_names)
    return plan.model_copy(
        update={"columns_needed": [c for c in plan.columns_needed if c in known]}
    )
