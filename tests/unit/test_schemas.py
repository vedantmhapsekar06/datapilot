import pytest
from pydantic import ValidationError

from datapilot.schemas import (
    AnswerResponse,
    AnswerType,
    CheckName,
    CheckResult,
    CodeAttempt,
    ColumnKind,
    ColumnProfile,
    DataProfile,
    ExecutionResult,
    Plan,
    ResultKind,
    RunStatus,
    RunTrace,
    Verdict,
    VerdictStatus,
)


def _passing_checks() -> list[CheckResult]:
    return [CheckResult(name=name, passed=True) for name in CheckName]


def test_plan_requires_clarifying_question_when_ambiguous():
    with pytest.raises(ValidationError, match="clarifying_question"):
        Plan(intent="?", expected_answer_type=AnswerType.TEXT, is_ambiguous=True)


def test_plan_requires_steps_when_not_ambiguous():
    with pytest.raises(ValidationError, match="at least one step"):
        Plan(intent="mean age", expected_answer_type=AnswerType.NUMBER)


def test_plan_parses_llm_json():
    plan = Plan.model_validate_json(
        '{"intent": "Average fare by class", "columns_needed": ["pclass", "fare"],'
        ' "steps": ["group by pclass", "mean of fare"], "expected_answer_type": "table"}'
    )
    assert plan.expected_answer_type is AnswerType.TABLE
    assert not plan.is_ambiguous


def test_extra_fields_rejected():
    with pytest.raises(ValidationError):
        Plan.model_validate(
            {"intent": "x", "steps": ["y"], "expected_answer_type": "number", "confidence": 0.9}
        )


def test_verdict_verified_requires_all_checks_passing():
    failing = [*_passing_checks()[:-1], CheckResult(name=CheckName.GROUNDING, passed=False)]
    with pytest.raises(ValidationError):
        Verdict(status=VerdictStatus.VERIFIED, attempts_used=1, checks=failing)
    Verdict(status=VerdictStatus.VERIFIED, attempts_used=1, checks=_passing_checks())


def test_could_not_verify_requires_reason():
    with pytest.raises(ValidationError, match="reason"):
        Verdict(status=VerdictStatus.COULD_NOT_VERIFY, attempts_used=3)


def test_code_attempt_passed():
    attempt = CodeAttempt(attempt=1, code="result = 1")
    assert not attempt.passed  # no checks run yet
    attempt.checks = _passing_checks()
    assert attempt.passed


def test_answer_response_status_fields():
    with pytest.raises(ValidationError):
        AnswerResponse(run_id="r", status=RunStatus.ANSWERED)
    with pytest.raises(ValidationError):
        AnswerResponse(run_id="r", status=RunStatus.NEEDS_CLARIFICATION)


def test_run_trace_round_trip():
    profile = DataProfile(
        file_name="t.csv",
        n_rows=3,
        n_cols=1,
        columns=[
            ColumnProfile(
                name="age",
                dtype="float64",
                kind=ColumnKind.NUMERIC,
                null_count=0,
                unique_count=3,
                min=1.0,
                max=3.0,
                mean=2.0,
            )
        ],
    )
    trace = RunTrace(
        session_id="s1",
        question="What is the mean age?",
        profile=profile,
        attempts=[
            CodeAttempt(
                attempt=1,
                code="result = df['age'].mean()",
                execution=ExecutionResult(ok=True, result_kind=ResultKind.SCALAR, result=2.0),
                checks=_passing_checks(),
            )
        ],
        verdict=Verdict(status=VerdictStatus.VERIFIED, attempts_used=1, checks=_passing_checks()),
        answer="The mean age is 2.0.",
        status=RunStatus.ANSWERED,
    )
    restored = RunTrace.model_validate_json(trace.model_dump_json())
    assert restored == trace
    assert restored.profile.column("age").mean == 2.0
