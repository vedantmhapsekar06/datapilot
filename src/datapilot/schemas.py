"""All Pydantic models shared across DataPilot.

Every agent returns one of these models, and the API serialises them directly. Keeping them in
one module means the contract between planner, analyst, verifier, storage and UI lives in one
place.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _now() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    """Return a random 32-character hex id."""
    return uuid4().hex


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- Data profile -------------------------------------------------------------------------------


class ColumnKind(StrEnum):
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    DATETIME = "datetime"
    BOOLEAN = "boolean"
    TEXT = "text"


class TopValue(_Model):
    value: str
    count: int = Field(ge=0)


class ColumnProfile(_Model):
    name: str
    dtype: str = Field(description="pandas dtype as a string, e.g. 'float64'")
    kind: ColumnKind
    null_count: int = Field(ge=0)
    unique_count: int = Field(ge=0)
    min: float | str | None = None
    max: float | str | None = None
    mean: float | None = None
    top_values: list[TopValue] = Field(default_factory=list)


class DataProfile(_Model):
    """What the LLM sees about a file. The full file never leaves the machine."""

    file_name: str
    n_rows: int = Field(ge=0)
    n_cols: int = Field(ge=0, description="Columns in the file, including omitted ones")
    columns: list[ColumnProfile]
    omitted_columns: int = Field(default=0, ge=0, description="Columns past profile.max_columns")
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)

    def column(self, name: str) -> ColumnProfile | None:
        """Return the profile of column `name`, or None if it is not profiled."""
        return next((c for c in self.columns if c.name == name), None)

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


# --- Planning -----------------------------------------------------------------------------------


class AnswerType(StrEnum):
    NUMBER = "number"
    TABLE = "table"
    CHART = "chart"
    TEXT = "text"


class Plan(_Model):
    intent: str = Field(description="One sentence: what the user wants to know")
    columns_needed: list[str] = Field(default_factory=list)
    steps: list[str] = Field(default_factory=list)
    expected_answer_type: AnswerType = AnswerType.TEXT
    is_ambiguous: bool = False
    clarifying_question: str | None = None
    answerable: bool = True
    unanswerable_reason: str | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> Plan:
        if self.is_ambiguous and not (self.clarifying_question or "").strip():
            raise ValueError("an ambiguous plan must include a clarifying_question")
        if not self.answerable and not (self.unanswerable_reason or "").strip():
            raise ValueError("an unanswerable plan must include an unanswerable_reason")
        if self.answerable and not self.is_ambiguous and not self.steps:
            raise ValueError("an answerable plan must include at least one step")
        return self

    @property
    def runnable(self) -> bool:
        """True when the pipeline should go on to write and run code."""
        return self.answerable and not self.is_ambiguous


# --- Code and execution -------------------------------------------------------------------------


class AttemptRole(StrEnum):
    PRIMARY = "primary"
    CROSS_CHECK = "cross_check"


class ResultKind(StrEnum):
    SCALAR = "scalar"
    STRING = "string"
    LIST = "list"
    DICT = "dict"
    DATAFRAME = "dataframe"
    NONE = "none"


class ExecutionResult(_Model):
    ok: bool = Field(description="Process exited cleanly and `result` exists")
    exit_code: int | None = None
    timed_out: bool = False
    blocked: bool = Field(default=False, description="Rejected by static checks, never ran")
    stdout: str = ""
    stderr: str = ""
    output_truncated: bool = False
    result_kind: ResultKind = ResultKind.NONE
    result: Any = Field(default=None, description="JSON-safe form of `result`")
    chart_paths: list[str] = Field(default_factory=list)
    duration_ms: int = Field(default=0, ge=0)
    error: str | None = Field(default=None, description="Traceback or sandbox error")


class CheckName(StrEnum):
    STATIC = "static"
    EXECUTION = "execution"
    TYPE = "type"
    SANITY = "sanity"
    CROSS_CHECK = "cross_check"
    GROUNDING = "grounding"


class CheckResult(_Model):
    name: CheckName
    passed: bool
    message: str = ""


class CodeAttempt(_Model):
    attempt: int = Field(ge=1, description="1 = first try, 2+ = repairs")
    role: AttemptRole = AttemptRole.PRIMARY
    code: str
    feedback: str | None = Field(default=None, description="Error fed back to get this attempt")
    execution: ExecutionResult | None = None
    checks: list[CheckResult] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_now)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)

    def first_failure(self) -> CheckResult | None:
        return next((c for c in self.checks if not c.passed), None)


# --- Verdict and run trace ----------------------------------------------------------------------


class VerdictStatus(StrEnum):
    VERIFIED = "verified"  # passed every check on the first attempt
    REPAIRED = "repaired"  # passed every check after at least one repair
    COULD_NOT_VERIFY = "could_not_verify"


class Verdict(_Model):
    status: VerdictStatus
    attempts_used: int = Field(ge=0)
    checks: list[CheckResult] = Field(default_factory=list, description="Checks of final attempt")
    reason: str | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> Verdict:
        if self.status is VerdictStatus.COULD_NOT_VERIFY:
            if not self.reason:
                raise ValueError("could_not_verify needs a reason")
        elif not self.checks or not all(c.passed for c in self.checks):
            raise ValueError(f"{self.status} requires every check to pass")
        return self


class RunStatus(StrEnum):
    ANSWERED = "answered"
    NEEDS_CLARIFICATION = "needs_clarification"
    UNANSWERABLE = "unanswerable"
    COULD_NOT_VERIFY = "could_not_verify"
    ERROR = "error"


class RunTrace(_Model):
    """Everything that happened while answering one question. Stored and shown in the UI."""

    run_id: str = Field(default_factory=new_id)
    session_id: str
    question: str
    mode: str = "full"
    status: RunStatus | None = None
    plan: Plan | None = None
    attempts: list[CodeAttempt] = Field(default_factory=list)
    verdict: Verdict | None = None
    answer: str | None = None
    final_result: Any = None
    final_result_kind: ResultKind = ResultKind.NONE
    chart_urls: list[str] = Field(default_factory=list)
    llm_calls: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    latency_ms: int = Field(default=0, ge=0)
    timings_ms: dict[str, int] = Field(default_factory=dict)
    message: str | None = None
    created_at: datetime = Field(default_factory=_now)

    def primary_attempts(self) -> list[CodeAttempt]:
        return [a for a in self.attempts if a.role is AttemptRole.PRIMARY]


class AnswerResponse(_Model):
    """What the API returns for one question."""

    run_id: str
    session_id: str
    question: str
    status: RunStatus
    answer: str | None = None
    clarifying_question: str | None = None
    message: str | None = Field(default=None, description="Reason, for non-answered statuses")
    result: Any = None
    result_kind: ResultKind = ResultKind.NONE
    chart_urls: list[str] = Field(default_factory=list)
    code: str | None = Field(default=None, description="The code that produced the answer")
    verdict: Verdict | None = None
    trace: RunTrace | None = None

    @model_validator(mode="after")
    def _check_status_fields(self) -> AnswerResponse:
        if self.status is RunStatus.ANSWERED and not self.answer:
            raise ValueError("an answered response needs an answer")
        if self.status is RunStatus.NEEDS_CLARIFICATION and not self.clarifying_question:
            raise ValueError("needs_clarification requires a clarifying_question")
        if (
            self.status in (RunStatus.UNANSWERABLE, RunStatus.COULD_NOT_VERIFY, RunStatus.ERROR)
            and not self.message
        ):
            raise ValueError(f"{self.status} requires a message")
        return self


# --- API ----------------------------------------------------------------------------------------


class SessionResponse(_Model):
    session_id: str
    file_name: str
    n_rows: int
    n_cols: int
    profile: DataProfile


class AskRequest(_Model):
    question: str = Field(min_length=1)


class HealthResponse(_Model):
    status: str
    version: str
    llm_primary: str
    llm_key_configured: bool
    ollama_enabled: bool
