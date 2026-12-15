"""The DataPilot state machine.

plan -> code -> run -> verify -> (repair -> run -> verify)* -> answer

Modes:
- "full":            every verifier check, repair loop, cross-check and grounding.
- "planner_analyst": plan, write code, run once, word the answer. No verifier, no repair.
                     Used as a benchmark baseline.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Literal

from datapilot.agents import Analyst, Narrator, Planner, Verifier, feedback_for
from datapilot.agents.verifier import summarize_result
from datapilot.config import Settings
from datapilot.llm import CallBudget, LLMClient, LLMError, StructuredLLM
from datapilot.sandbox import Executor
from datapilot.schemas import (
    AnswerResponse,
    AnswerType,
    AttemptRole,
    CheckName,
    CheckResult,
    CodeAttempt,
    ExecutionResult,
    Plan,
    RunStatus,
    RunTrace,
    Verdict,
    VerdictStatus,
)
from datapilot.storage import SessionRecord, Storage

logger = logging.getLogger(__name__)

Mode = Literal["full", "planner_analyst"]


@dataclass
class _CrossState:
    """The independent solution, kept across repair attempts until it is challenged."""

    execution: ExecutionResult | None = None
    feedback: str | None = None
    code: str | None = None
    stale: bool = True
    history: list[str] = field(default_factory=list)


class Orchestrator:
    """Answers one question about one session's data and records the full trace."""

    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        executor: Executor,
        storage: Storage | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.executor = executor
        self.storage = storage
        self.planner = Planner(StructuredLLM(llm, settings.llm.max_parse_retries))
        self.analyst = Analyst(llm)
        self.narrator = Narrator(
            llm, settings.verifier.grounding_rel_tol, settings.verifier.grounding_retries
        )
        self.verifier = Verifier(settings.verifier, settings.sandbox.allowed_imports)
        self.chart_dir = settings.resolve(settings.storage.artifacts_dir) / "charts"

    # public ------------------------------------------------------------------------------------

    def ask(self, session: SessionRecord, question: str, mode: Mode = "full") -> AnswerResponse:
        """Run the pipeline. Never raises for model, data or sandbox failures."""
        started = time.perf_counter()
        budget = CallBudget(max_calls=self.settings.llm.budget.max_calls_per_run)
        trace = RunTrace(session_id=session.id, question=question, mode=mode)
        try:
            self._run(session, question, mode, trace, budget)
        except LLMError as exc:
            logger.warning("Run %s stopped by LLM error: %s", trace.run_id, exc)
            trace.status = RunStatus.ERROR
            trace.message = str(exc)
        except Exception as exc:  # last line of defence: the API must not crash
            logger.exception("Run %s failed unexpectedly", trace.run_id)
            trace.status = RunStatus.ERROR
            trace.message = f"Internal error: {type(exc).__name__}: {exc}"
        trace.llm_calls = budget.calls
        trace.cache_hits = budget.cache_hits
        trace.latency_ms = int((time.perf_counter() - started) * 1000)
        if self.storage is not None:
            self.storage.save_run(trace)
        return to_response(trace)

    # internals ---------------------------------------------------------------------------------

    def _timed(self, trace: RunTrace, key: str, started: float) -> None:
        elapsed = int((time.perf_counter() - started) * 1000)
        trace.timings_ms[key] = trace.timings_ms.get(key, 0) + elapsed

    def _run(
        self,
        session: SessionRecord,
        question: str,
        mode: Mode,
        trace: RunTrace,
        budget: CallBudget,
    ) -> None:
        profile = session.profile
        t = time.perf_counter()
        plan = self.planner.plan(question, profile, budget)
        self._timed(trace, "plan", t)
        trace.plan = plan

        if not plan.answerable:
            trace.status = RunStatus.UNANSWERABLE
            trace.message = plan.unanswerable_reason
            return
        if plan.is_ambiguous:
            trace.status = RunStatus.NEEDS_CLARIFICATION
            trace.message = plan.clarifying_question
            return

        if mode == "planner_analyst":
            self._run_unverified(session, question, plan, trace, budget)
            return

        cross = _CrossState()
        feedback: str | None = None
        previous_code: str | None = None
        last_failure = "no attempt was made"
        max_attempts = 1 + self.settings.verifier.max_repair_attempts

        for number in range(1, max_attempts + 1):
            attempt, execution = self._primary_attempt(
                session, plan, trace, budget, number, feedback, previous_code
            )
            checks = self.verifier.pre_checks(attempt.code, execution, plan, profile)
            attempt.checks = checks
            failure = next((c for c in checks if not c.passed), None)

            if failure is None and self.settings.verifier.cross_check:
                cross_check = self._cross_check(
                    session, plan, trace, budget, number, execution, cross
                )
                attempt.checks.append(cross_check)
                if cross.execution is None:  # independent solution never ran: cannot verify
                    self._could_not_verify(trace, number, attempt, cross_check.message)
                    return
                failure = None if cross_check.passed else cross_check

            if failure is not None:
                last_failure = f"{failure.name}: {failure.message}"
                feedback = feedback_for(failure, execution)
                previous_code = attempt.code
                logger.info("Run %s attempt %d failed %s", trace.run_id, number, failure.name)
                continue

            t = time.perf_counter()
            answer, grounding = self.narrator.narrate(
                question, execution.result_kind, execution.result, profile, budget
            )
            self._timed(trace, "narrate", t)
            attempt.checks.append(grounding)
            if not grounding.passed:  # template wording is grounded by construction
                self._could_not_verify(trace, number, attempt, grounding.message)
                return

            status = VerdictStatus.VERIFIED if number == 1 else VerdictStatus.REPAIRED
            trace.verdict = Verdict(status=status, attempts_used=number, checks=attempt.checks)
            self._finish_answered(trace, answer, execution)
            return

        last = trace.primary_attempts()[-1]
        self._could_not_verify(trace, max_attempts, last, last_failure)

    def _primary_attempt(
        self,
        session: SessionRecord,
        plan: Plan,
        trace: RunTrace,
        budget: CallBudget,
        number: int,
        feedback: str | None,
        previous_code: str | None,
    ) -> tuple[CodeAttempt, ExecutionResult]:
        t = time.perf_counter()
        code = self.analyst.write_code(
            plan, session.profile, budget, previous_code=previous_code, feedback=feedback
        )
        self._timed(trace, "code", t)
        attempt = CodeAttempt(attempt=number, code=code, feedback=feedback)
        trace.attempts.append(attempt)
        t = time.perf_counter()
        execution = self.executor.execute(
            code,
            session.data_path,
            chart_dir=self.chart_dir,
            chart_prefix=f"{trace.run_id}_{number}",
            charts_enabled=plan.expected_answer_type is AnswerType.CHART,
        )
        self._timed(trace, "run", t)
        attempt.execution = execution
        return attempt, execution

    def _cross_check(
        self,
        session: SessionRecord,
        plan: Plan,
        trace: RunTrace,
        budget: CallBudget,
        number: int,
        primary: ExecutionResult,
        cross: _CrossState,
    ) -> CheckResult:
        """Check 5. Builds (or reuses) the independent solution and compares results."""
        if cross.stale or cross.execution is None:
            cross.execution = None
            tries = 1 + self.settings.verifier.cross_check_retries
            cc_feedback, cc_previous = cross.feedback, cross.code
            for _ in range(tries):
                t = time.perf_counter()
                code = self.analyst.write_code(
                    plan,
                    session.profile,
                    budget,
                    cross_check=True,
                    previous_code=cc_previous,
                    feedback=cc_feedback,
                )
                self._timed(trace, "cross_check", t)
                t = time.perf_counter()
                execution = self.executor.execute(
                    code,
                    session.data_path,
                    chart_dir=self.chart_dir,
                    chart_prefix=f"{trace.run_id}_{number}_cc",
                    charts_enabled=False,
                )
                self._timed(trace, "run", t)
                attempt = CodeAttempt(
                    attempt=number,
                    role=AttemptRole.CROSS_CHECK,
                    code=code,
                    feedback=cc_feedback,
                    execution=execution,
                )
                attempt.checks = self.verifier.pre_checks(
                    code, execution, plan, session.profile, charts_expected=False
                )
                trace.attempts.append(attempt)
                failure = attempt.first_failure()
                if failure is None:
                    cross.execution, cross.code, cross.stale = execution, code, False
                    break
                cc_feedback = feedback_for(failure, execution)
                cc_previous = code
                cross.history.append(f"{failure.name}: {failure.message}")
            if cross.execution is None:
                return CheckResult(
                    name=CheckName.CROSS_CHECK,
                    passed=False,
                    message="could not build an independent solution to compare against: "
                    + (cross.history[-1] if cross.history else "unknown error"),
                )

        match, detail = self.verifier.compare(primary, cross.execution)
        if match:
            return CheckResult(name=CheckName.CROSS_CHECK, passed=True, message=detail)
        # Both sides are challenged on the next attempt: neither is assumed to be right.
        cross.stale = True
        cross.feedback = (
            f"[cross_check mismatch] {detail}. Another analyst's independent result was: "
            f"{summarize_result(primary.result_kind, primary.result)}. Re-read the plan and "
            "re-check filters, null handling and aggregation; keep your answer if it is correct."
        )
        return CheckResult(
            name=CheckName.CROSS_CHECK,
            passed=False,
            message=(
                f"{detail}. An independent solution produced "
                f"{summarize_result(cross.execution.result_kind, cross.execution.result)}. "
                "Re-check filters, null handling and aggregation against the plan."
            ),
        )

    def _run_unverified(
        self,
        session: SessionRecord,
        question: str,
        plan: Plan,
        trace: RunTrace,
        budget: CallBudget,
    ) -> None:
        attempt, execution = self._primary_attempt(session, plan, trace, budget, 1, None, None)
        if not execution.ok:
            trace.status = RunStatus.ERROR
            trace.message = f"The generated code failed: {execution.error}"
            return
        t = time.perf_counter()
        answer, grounding = self.narrator.narrate(
            question, execution.result_kind, execution.result, session.profile, budget
        )
        self._timed(trace, "narrate", t)
        attempt.checks = [grounding]
        self._finish_answered(trace, answer, execution)

    def _finish_answered(self, trace: RunTrace, answer: str, execution: ExecutionResult) -> None:
        trace.status = RunStatus.ANSWERED
        trace.answer = answer
        trace.final_result = execution.result
        trace.final_result_kind = execution.result_kind
        trace.chart_urls = [f"/charts/{name}" for name in execution.chart_paths]

    def _could_not_verify(
        self, trace: RunTrace, attempts_used: int, attempt: CodeAttempt, reason: str
    ) -> None:
        trace.status = RunStatus.COULD_NOT_VERIFY
        trace.message = (
            f"Could not verify an answer after {attempts_used} attempt(s). Last problem: {reason}"
        )
        trace.verdict = Verdict(
            status=VerdictStatus.COULD_NOT_VERIFY,
            attempts_used=attempts_used,
            checks=attempt.checks,
            reason=reason,
        )


def to_response(trace: RunTrace, include_trace: bool = True) -> AnswerResponse:
    """Build the API response for a finished trace."""
    primaries = trace.primary_attempts()
    final_code = primaries[-1].code if primaries else None
    answered = trace.status is RunStatus.ANSWERED
    status = trace.status or RunStatus.ERROR
    needs_message = status not in (RunStatus.ANSWERED, RunStatus.NEEDS_CLARIFICATION)
    return AnswerResponse(
        run_id=trace.run_id,
        session_id=trace.session_id,
        question=trace.question,
        status=status,
        answer=trace.answer if answered else None,
        clarifying_question=trace.message if status is RunStatus.NEEDS_CLARIFICATION else None,
        message=(trace.message or "Unknown error") if needs_message else None,
        result=trace.final_result if answered else None,
        result_kind=trace.final_result_kind,
        chart_urls=trace.chart_urls if answered else [],
        code=final_code,
        verdict=trace.verdict,
        trace=trace if include_trace else None,
    )
