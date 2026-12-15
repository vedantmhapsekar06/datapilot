"""Verifier: the six ordered checks that decide whether an answer can be trusted.

1. static      AST safety checks pass
2. execution   clean exit, inside the timeout, `result` exists
3. type        `result` matches the Plan's expected answer type
4. sanity      columns exist, result not empty/all-NaN, values plausible against the profile
5. cross_check an independent second solution agrees within tolerance
6. grounding   every number in the final answer appears in `result`

Checks 1-4 live in `pre_checks`; 5 and 6 need extra LLM calls and are driven by the pipeline,
using `results_match` and `grounding_check` from this module.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Iterable
from typing import Any

from datapilot.config import VerifierConfig
from datapilot.sandbox.ast_checks import check_code
from datapilot.schemas import (
    AnswerType,
    CheckName,
    CheckResult,
    ColumnKind,
    DataProfile,
    ExecutionResult,
    Plan,
    ResultKind,
)

_RANGE_AGGS = {"mean", "median", "min", "max", "quantile"}
_COUNT_AGGS = {"count", "nunique", "size", "len"}
_NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?%?")
_UNSIGNED_NUMBER = re.compile(r"\d+(?:\.\d+)?")


# --- Value helpers ------------------------------------------------------------------------------


def flatten_result(kind: ResultKind | str, value: Any) -> tuple[list[float], list[str]]:
    """Split a serialised result into its numeric values and its string values."""
    nums: list[float] = []
    strs: list[str] = []

    def visit(v: Any, is_key: bool = False) -> None:
        if v is None:
            return
        if isinstance(v, bool):
            nums.append(float(v))
        elif isinstance(v, int | float):
            if not (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
                nums.append(float(v))
        elif isinstance(v, str):
            parsed = _parse_number(v) if is_key else None
            if parsed is not None:
                nums.append(parsed)
            else:
                strs.append(v.strip().lower())
        elif isinstance(v, dict):
            for k, item in v.items():
                visit(k, is_key=True)
                visit(item)
        elif isinstance(v, list):
            for item in v:
                visit(item)

    if str(kind) == ResultKind.DATAFRAME and isinstance(value, dict) and "data" in value:
        for row in value["data"]:
            for cell in row:
                visit(cell)
    else:
        visit(value)
    return nums, strs


def _parse_number(text: str) -> float | None:
    try:
        return float(text.replace(",", "").strip())
    except ValueError:
        return None


def _is_number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _close(a: float, b: float, rel_tol: float, abs_tol: float) -> bool:
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


def results_match(
    kind_a: ResultKind | str,
    value_a: Any,
    kind_b: ResultKind | str,
    value_b: Any,
    rel_tol: float,
    abs_tol: float,
) -> tuple[bool, str]:
    """Compare two serialised results, ignoring column names, row order and container type.

    Numbers are compared as sorted lists within tolerance, strings as sorted multisets.
    Returns (match, explanation).
    """
    rows_a = _row_count(kind_a, value_a)
    rows_b = _row_count(kind_b, value_b)
    if _is_truncated(kind_a, value_a) or _is_truncated(kind_b, value_b):
        if rows_a == rows_b:
            return True, f"large results: compared row counts only ({rows_a} rows each)"
        return False, f"row counts differ: {rows_a} vs {rows_b}"

    nums_a, strs_a = flatten_result(kind_a, value_a)
    nums_b, strs_b = flatten_result(kind_b, value_b)

    if len(nums_a) == 1 and len(nums_b) == 1 and not strs_a and not strs_b:
        a, b = nums_a[0], nums_b[0]
        if _close(a, b, rel_tol, abs_tol):
            return True, f"both results are {a:.6g}"
        if _close(a, b * 100, rel_tol, abs_tol) or _close(a * 100, b, rel_tol, abs_tol):
            return True, f"results agree up to a percentage scale ({a:.6g} vs {b:.6g})"
        return False, f"values differ: {a:.6g} vs {b:.6g}"

    if len(nums_a) != len(nums_b):
        return False, (
            f"different number of numeric values: {len(nums_a)} vs {len(nums_b)} "
            f"(rows {rows_a} vs {rows_b})"
        )
    for a, b in zip(sorted(nums_a), sorted(nums_b), strict=True):
        if not _close(a, b, rel_tol, abs_tol):
            return False, f"numeric values differ, e.g. {a:.6g} vs {b:.6g}"
    if sorted(strs_a) != sorted(strs_b):
        diff = sorted(set(strs_a) ^ set(strs_b))[:5]
        return False, f"labels differ: {diff}"
    return True, f"{len(nums_a)} numeric values and {len(strs_a)} labels agree"


def _row_count(kind: ResultKind | str, value: Any) -> int:
    if str(kind) == ResultKind.DATAFRAME and isinstance(value, dict):
        return int(value.get("n_rows", 0))
    if isinstance(value, list | dict):
        return len(value)
    return 1


def _is_truncated(kind: ResultKind | str, value: Any) -> bool:
    return (
        str(kind) == ResultKind.DATAFRAME
        and isinstance(value, dict)
        and value.get("n_rows", 0) > len(value.get("data", []))
    )


def summarize_result(kind: ResultKind | str, value: Any, limit: int = 400) -> str:
    """A short, human-readable preview of a serialised result for feedback messages."""
    if str(kind) == ResultKind.DATAFRAME and isinstance(value, dict):
        rows = value.get("data", [])[:5]
        text = f"table {value.get('columns')} with {value.get('n_rows')} rows, first rows {rows}"
    else:
        text = f"{kind}: {value!r}"
    return text if len(text) <= limit else text[: limit - 3] + "..."


# --- Code inspection ----------------------------------------------------------------------------


def _df_columns_used(code: str) -> tuple[set[str], set[str]]:
    """Return (columns read via df[...], columns created via df[...] = ...)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set(), set()
    read: set[str] = set()
    created: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "df"
        ):
            target = created if isinstance(node.ctx, ast.Store) else read
            for const in ast.walk(node.slice):
                if isinstance(const, ast.Constant) and isinstance(const.value, str):
                    target.add(const.value)
    return read, created


def _result_calls(code: str) -> tuple[set[str], set[str]]:
    """Return (method/function names called, df columns read) in the assignments to `result`."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set(), set()
    calls: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "result" for t in node.targets
        ):
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Attribute):
                        calls.add(sub.func.attr)
                    elif isinstance(sub.func, ast.Name):
                        calls.add(sub.func.id)
    read, _ = _df_columns_used(code)
    return calls, read


# --- The checks ---------------------------------------------------------------------------------


def static_check(code: str, allowed_imports: Iterable[str]) -> CheckResult:
    """Check 1: AST safety."""
    violations = check_code(code, allowed_imports)
    if violations:
        return CheckResult(
            name=CheckName.STATIC,
            passed=False,
            message="Unsafe or disallowed code:\n- " + "\n- ".join(violations),
        )
    return CheckResult(name=CheckName.STATIC, passed=True, message="no unsafe constructs")


def execution_check(execution: ExecutionResult) -> CheckResult:
    """Check 2: the process ran cleanly within the timeout and produced `result`."""
    if execution.ok:
        return CheckResult(
            name=CheckName.EXECUTION, passed=True, message=f"ran in {execution.duration_ms} ms"
        )
    return CheckResult(
        name=CheckName.EXECUTION,
        passed=False,
        message=execution.error or "execution failed with no error message",
    )


def type_check(execution: ExecutionResult, plan: Plan, *, charts_expected: bool) -> CheckResult:
    """Check 3: `result` has the shape the plan asked for."""
    kind, value = execution.result_kind, execution.result
    expected = plan.expected_answer_type

    def ok(message: str) -> CheckResult:
        return CheckResult(name=CheckName.TYPE, passed=True, message=message)

    def fail(message: str) -> CheckResult:
        return CheckResult(name=CheckName.TYPE, passed=False, message=message)

    if kind is ResultKind.NONE:
        return fail("`result` is None. Assign the final answer to `result`.")
    if expected is AnswerType.NUMBER:
        if kind is ResultKind.SCALAR and _is_number(value):
            return ok("single number as expected")
        if (
            kind is ResultKind.DATAFRAME
            and value.get("n_rows") == 1
            and len(value.get("columns", [])) == 1
        ):
            return ok("1x1 table accepted as a number")
        return fail(
            f"Expected a single number in `result`, got {kind}. "
            "Reduce it to one value, e.g. result = float(...)."
        )
    if expected is AnswerType.TABLE:
        if kind in (ResultKind.DATAFRAME, ResultKind.DICT, ResultKind.LIST):
            return ok(f"{kind} as expected for a table")
        return fail(f"Expected a table (DataFrame) in `result`, got {kind}.")
    if expected is AnswerType.CHART:
        if charts_expected and not execution.chart_paths:
            return fail("Expected a chart: build a matplotlib figure and call save_chart(fig).")
        return ok("chart saved and data returned" if charts_expected else "chart data returned")
    return ok(f"{kind} accepted for a text answer")


def sanity_check(
    execution: ExecutionResult, plan: Plan, profile: DataProfile, code: str
) -> CheckResult:
    """Check 4: data sanity against the profile."""

    def fail(message: str) -> CheckResult:
        return CheckResult(name=CheckName.SANITY, passed=False, message=message)

    known = set(profile.column_names)
    if not profile.omitted_columns:
        read, created = _df_columns_used(code)
        missing = sorted((read | set(plan.columns_needed)) - known - created)
        if missing:
            return fail(
                f"Unknown column(s) {missing}. Valid columns: {sorted(known)} (case-sensitive)."
            )

    kind, value = execution.result_kind, execution.result
    if kind is ResultKind.DATAFRAME:
        n_rows = value.get("n_rows", 0)
        if n_rows == 0:
            return fail(
                "`result` is an empty table. Check filter values against the profile's top "
                "values (they are case-sensitive)."
            )
        cells = [c for row in value.get("data", []) for c in row]
        if cells and all(c is None for c in cells):
            return fail("`result` contains only missing values (NaN). Handle nulls with dropna.")
        if n_rows > profile.n_rows:
            return fail(
                f"`result` has {n_rows} rows but the data has only {profile.n_rows}; "
                "check for an accidental merge or explode."
            )
    elif kind in (ResultKind.LIST, ResultKind.DICT) and not value:
        return fail("`result` is empty.")
    elif kind is ResultKind.STRING and not str(value).strip():
        return fail("`result` is an empty string.")
    elif kind is ResultKind.SCALAR and _is_number(value):
        message = _scalar_plausibility(float(value), profile, code)
        if message:
            return fail(message)
    return CheckResult(name=CheckName.SANITY, passed=True, message="result is plausible")


def _scalar_plausibility(value: float, profile: DataProfile, code: str) -> str | None:
    calls, read = _result_calls(code)
    numeric_cols = [
        c for c in read if (col := profile.column(c)) and col.kind is ColumnKind.NUMERIC
    ]
    if (
        len(read) == 1
        and len(numeric_cols) == 1
        and calls & _RANGE_AGGS
        and not calls - _RANGE_AGGS - {"float", "round", "int", "dropna", "abs"}
    ):
        col = profile.column(numeric_cols[0])
        lo, hi = col.min, col.max
        if isinstance(lo, int | float) and isinstance(hi, int | float):
            slack = 1e-6 * max(1.0, abs(lo), abs(hi))
            if not (lo - slack <= value <= hi + slack):
                return (
                    f"{value:.6g} is outside the observed range of '{col.name}' "
                    f"[{lo}, {hi}], which is impossible for {sorted(calls & _RANGE_AGGS)}."
                )
    is_count = calls & _COUNT_AGGS and not calls & {"sum", "mean", "cumsum", "prod"}
    if is_count and (value < 0 or value > profile.n_rows):
        return f"A count of {value:.6g} is impossible for {profile.n_rows} rows of data."
    return None


def grounding_check(
    answer: str,
    kind: ResultKind | str,
    result: Any,
    question: str,
    profile: DataProfile,
    rel_tol: float,
) -> CheckResult:
    """Check 6: every number in `answer` appears in `result` or the question (rounding allowed)."""
    allowed, _ = flatten_result(kind, result)
    for text in _strings_in(result):
        allowed += [float(n) for n in _UNSIGNED_NUMBER.findall(text)]
    allowed += [float(n) for n in _UNSIGNED_NUMBER.findall(question)]
    allowed += [float(_row_count(kind, result)), float(profile.n_rows), float(profile.n_cols)]
    if str(kind) == ResultKind.DATAFRAME and isinstance(result, dict):
        allowed.append(float(len(result.get("columns", []))))

    ungrounded = []
    for token in _NUMBER.findall(answer):
        if not _grounded(token, allowed, rel_tol):
            ungrounded.append(token)
    if ungrounded:
        return CheckResult(
            name=CheckName.GROUNDING,
            passed=False,
            message=f"numbers not found in the result: {', '.join(ungrounded[:6])}",
        )
    return CheckResult(
        name=CheckName.GROUNDING, passed=True, message="every number in the answer is in the result"
    )


def _strings_in(value: Any) -> list[str]:
    found: list[str] = []
    if isinstance(value, str):
        found.append(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            found += _strings_in(k) + _strings_in(v)
    elif isinstance(value, list):
        for v in value:
            found += _strings_in(v)
    return found


def _grounded(token: str, allowed: list[float], rel_tol: float) -> bool:
    is_percent = token.endswith("%")
    raw = token.rstrip("%").replace(",", "")
    try:
        number = float(raw)
    except ValueError:
        return True
    decimals = len(raw.split(".")[1]) if "." in raw else 0
    half_unit = 0.5 * 10 ** (-decimals)
    candidates = [(number, half_unit)]
    if is_percent:  # "38.4%" may stand for 0.384 in the result
        candidates.append((number / 100, half_unit / 100))
    for cand, rounding in candidates:
        for ref in allowed:
            if abs(cand - ref) <= max(rel_tol * abs(ref), rounding, 1e-9):
                return True
            if abs(cand - abs(ref)) <= max(rel_tol * abs(ref), rounding, 1e-9):
                return True  # "a drop of 5" when the result holds -5
    return False


class Verifier:
    """Runs checks 1-4 in order and turns failures into repair feedback."""

    def __init__(self, config: VerifierConfig, allowed_imports: Iterable[str]) -> None:
        self.config = config
        self.allowed_imports = tuple(allowed_imports)

    def pre_checks(
        self,
        code: str,
        execution: ExecutionResult,
        plan: Plan,
        profile: DataProfile,
        *,
        charts_expected: bool = True,
    ) -> list[CheckResult]:
        """Run static, execution, type and sanity checks, stopping at the first failure."""
        checks = [static_check(code, self.allowed_imports)]
        if not checks[-1].passed:
            return checks
        checks.append(execution_check(execution))
        if not checks[-1].passed:
            return checks
        checks.append(type_check(execution, plan, charts_expected=charts_expected))
        if not checks[-1].passed:
            return checks
        checks.append(sanity_check(execution, plan, profile, code))
        return checks

    def compare(self, primary: ExecutionResult, other: ExecutionResult) -> tuple[bool, str]:
        """Check 5: compare the primary result with the independent solution's result."""
        return results_match(
            primary.result_kind,
            primary.result,
            other.result_kind,
            other.result,
            self.config.rel_tol,
            self.config.abs_tol,
        )


def feedback_for(check: CheckResult, execution: ExecutionResult | None) -> str:
    """Build the repair message sent back to the Analyst for a failed check."""
    parts = [f"[{check.name} check failed] {check.message}"]
    if execution is not None and execution.stdout.strip():
        parts.append(f"stdout (last 500 chars):\n{execution.stdout[-500:]}")
    if execution is not None and execution.ok and check.name is not CheckName.EXECUTION:
        parts.append(
            f"Your result was: {summarize_result(execution.result_kind, execution.result)}"
        )
    return "\n".join(parts)
