"""Verifier checks, result comparison, grounding and template answers."""

import pytest

from datapilot.agents.common import extract_code, render_profile
from datapilot.agents.narrator import template_answer
from datapilot.agents.verifier import (
    execution_check,
    feedback_for,
    grounding_check,
    results_match,
    sanity_check,
    static_check,
    type_check,
)
from datapilot.schemas import (
    AnswerType,
    CheckName,
    ColumnKind,
    ColumnProfile,
    DataProfile,
    ExecutionResult,
    Plan,
    ResultKind,
)

ALLOWED = ("pandas", "numpy", "matplotlib.pyplot", "math", "datetime", "statistics")

PROFILE = DataProfile(
    file_name="t.csv",
    n_rows=100,
    n_cols=3,
    columns=[
        ColumnProfile(
            name="age",
            dtype="float64",
            kind=ColumnKind.NUMERIC,
            null_count=0,
            unique_count=50,
            min=1.0,
            max=80.0,
            mean=30.0,
        ),
        ColumnProfile(
            name="sex", dtype="str", kind=ColumnKind.CATEGORICAL, null_count=0, unique_count=2
        ),
        ColumnProfile(
            name="survived", dtype="int64", kind=ColumnKind.NUMERIC, null_count=0, unique_count=2
        ),
    ],
)


def plan(kind: AnswerType = AnswerType.NUMBER, columns=("age",)) -> Plan:
    return Plan(intent="x", columns_needed=list(columns), steps=["s"], expected_answer_type=kind)


def ok_exec(kind: ResultKind, value, charts=()) -> ExecutionResult:
    return ExecutionResult(ok=True, result_kind=kind, result=value, chart_paths=list(charts))


def table(columns, rows):
    return {"columns": columns, "data": rows, "n_rows": len(rows)}


# --- checks 1-4 ---------------------------------------------------------------------------------


def test_static_check():
    assert static_check("result = df['age'].mean()", ALLOWED).passed
    failed = static_check("import os\nresult = 1", ALLOWED)
    assert not failed.passed and "os" in failed.message


def test_execution_check():
    assert execution_check(ok_exec(ResultKind.SCALAR, 1)).passed
    failed = execution_check(ExecutionResult(ok=False, error="KeyError: 'x'"))
    assert not failed.passed and "KeyError" in failed.message


@pytest.mark.parametrize(
    ("kind", "execution", "passed"),
    [
        (AnswerType.NUMBER, ok_exec(ResultKind.SCALAR, 3.5), True),
        (AnswerType.NUMBER, ok_exec(ResultKind.SCALAR, True), False),
        (AnswerType.NUMBER, ok_exec(ResultKind.DATAFRAME, table(["a"], [[1]])), True),
        (AnswerType.NUMBER, ok_exec(ResultKind.DATAFRAME, table(["a", "b"], [[1, 2]])), False),
        (AnswerType.TABLE, ok_exec(ResultKind.DATAFRAME, table(["a"], [[1], [2]])), True),
        (AnswerType.TABLE, ok_exec(ResultKind.SCALAR, 2), False),
        (AnswerType.CHART, ok_exec(ResultKind.DATAFRAME, table(["a"], [[1]]), ["c.png"]), True),
        (AnswerType.CHART, ok_exec(ResultKind.DATAFRAME, table(["a"], [[1]])), False),
        (AnswerType.TEXT, ok_exec(ResultKind.STRING, "Gentoo"), True),
        (AnswerType.TEXT, ok_exec(ResultKind.NONE, None), False),
    ],
)
def test_type_check(kind, execution, passed):
    assert type_check(execution, plan(kind), charts_expected=True).passed is passed


def test_type_check_chart_without_drawing_for_cross_check():
    execution = ok_exec(ResultKind.DATAFRAME, table(["a"], [[1]]))
    assert type_check(execution, plan(AnswerType.CHART), charts_expected=False).passed


def test_sanity_unknown_column():
    check = sanity_check(
        ok_exec(ResultKind.SCALAR, 3), plan(), PROFILE, "result = df['Age'].mean()"
    )
    assert not check.passed and "Age" in check.message


def test_sanity_allows_created_columns():
    code = "df['adult'] = df['age'] > 18\nresult = df['adult'].mean()"
    assert sanity_check(ok_exec(ResultKind.SCALAR, 0.5), plan(), PROFILE, code).passed


def test_sanity_empty_and_all_nan():
    empty = ok_exec(ResultKind.DATAFRAME, {"columns": ["a"], "data": [], "n_rows": 0})
    assert not sanity_check(empty, plan(AnswerType.TABLE), PROFILE, "result = df").passed
    nans = ok_exec(ResultKind.DATAFRAME, table(["a"], [[None], [None]]))
    assert not sanity_check(nans, plan(AnswerType.TABLE), PROFILE, "result = df").passed


def test_sanity_mean_outside_observed_range():
    check = sanity_check(
        ok_exec(ResultKind.SCALAR, 250.0), plan(), PROFILE, "result = df['age'].mean()"
    )
    assert not check.passed and "observed range" in check.message
    ok = sanity_check(
        ok_exec(ResultKind.SCALAR, 29.7), plan(), PROFILE, "result = df['age'].mean()"
    )
    assert ok.passed


def test_sanity_impossible_count():
    code = "result = df['sex'].count()"
    assert not sanity_check(ok_exec(ResultKind.SCALAR, 500), plan(), PROFILE, code).passed
    assert sanity_check(ok_exec(ResultKind.SCALAR, 60), plan(), PROFILE, code).passed


def test_sanity_too_many_rows():
    rows = [[i] for i in range(10)]
    execution = ok_exec(ResultKind.DATAFRAME, {"columns": ["a"], "data": rows, "n_rows": 1000})
    assert not sanity_check(execution, plan(AnswerType.TABLE), PROFILE, "result = df").passed


# --- check 5: cross-check comparison ------------------------------------------------------------


def test_results_match_scalars_and_percent_scale():
    assert results_match("scalar", 0.3838, "scalar", 0.38380000001, 1e-6, 1e-9)[0]
    assert results_match("scalar", 0.3838, "scalar", 38.38, 1e-6, 1e-9)[0]
    match, detail = results_match("scalar", 3.0, "scalar", 5.0, 1e-6, 1e-9)
    assert not match and "differ" in detail


def test_results_match_ignores_column_names_and_order():
    a = table(["pclass", "rate"], [[1, 0.63], [2, 0.47], [3, 0.24]])
    b = table(["class", "survival"], [[3, 0.24], [1, 0.63], [2, 0.47]])
    assert results_match("dataframe", a, "dataframe", b, 1e-6, 1e-9)[0]


def test_results_match_dict_vs_table():
    a = {"female": 0.74, "male": 0.19}
    b = table(["sex", "rate"], [["female", 0.74], ["male", 0.19]])
    assert results_match("dict", a, "dataframe", b, 1e-6, 1e-9)[0]


def test_results_match_detects_label_and_value_differences():
    a = table(["k", "v"], [["x", 1], ["y", 2]])
    b = table(["k", "v"], [["x", 1], ["z", 2]])
    assert not results_match("dataframe", a, "dataframe", b, 1e-6, 1e-9)[0]
    c = table(["k", "v"], [["x", 1], ["y", 3]])
    assert not results_match("dataframe", a, "dataframe", c, 1e-6, 1e-9)[0]


def test_results_match_truncated_tables_compare_row_counts():
    a = {"columns": ["v"], "data": [[1]], "n_rows": 500}
    b = {"columns": ["v"], "data": [[2]], "n_rows": 500}
    assert results_match("dataframe", a, "dataframe", b, 1e-6, 1e-9)[0]


# --- check 6: grounding -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "passed"),
    [
        ("About 0.74 of women survived.", True),
        ("About 74.2% of women survived.", True),
        ("The survival rate was 0.742038.", True),
        ("About 0.9 of women survived.", False),
        ("Out of 100 passengers, 0.74 of women survived.", True),  # profile row count
        ("Women survived at 74.2%, 3 times more than 12 men.", False),
    ],
)
def test_grounding(answer, passed):
    check = grounding_check(
        answer, "scalar", 0.742038, "What share of women survived?", PROFILE, 0.01
    )
    assert check.passed is passed, check.message


def test_grounding_uses_tables_and_question_numbers():
    result = table(["year", "passengers"], [[1949, 1520], [1960, 5714]])
    q = "Totals for 1949 and 1960?"
    ok = grounding_check(
        "1960 had 5,714 passengers vs 1,520 in 1949.", "dataframe", result, q, PROFILE, 0.01
    )
    assert ok.passed
    bad = grounding_check("Traffic grew by 4194 passengers.", "dataframe", result, q, PROFILE, 0.01)
    assert not bad.passed and "4194" in bad.message


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        (ResultKind.SCALAR, 3.14159),
        (ResultKind.STRING, "Gentoo"),
        (ResultKind.DATAFRAME, table(["a", "b"], [[1, 2.5]])),
        (ResultKind.DATAFRAME, table(["a"], [[1], [2], [3]])),
        (ResultKind.LIST, [1, 2, 3, 4, 5, 6, 7]),
        (ResultKind.DICT, {"x": 1.5, "y": 2}),
    ],
)
def test_template_answer_is_always_grounded(kind, value):
    answer = template_answer(kind, value)
    assert grounding_check(answer, kind, value, "q", PROFILE, 0.01).passed, answer


def test_feedback_includes_error_and_result():
    check = type_check(ok_exec(ResultKind.STRING, "x"), plan(), charts_expected=True)
    text = feedback_for(check, ok_exec(ResultKind.STRING, "x"))
    assert "[type check failed]" in text and "Your result was" in text
    assert check.name is CheckName.TYPE


# --- helpers ------------------------------------------------------------------------------------


def test_extract_code_variants():
    assert extract_code("```python\nresult = 1\n```") == "result = 1"
    assert extract_code("Here:\n```py\nx = 1\nresult = x\n```\nDone") == "x = 1\nresult = x"
    assert extract_code("result = 2") == "result = 2"


def test_render_profile_is_compact():
    text = render_profile(PROFILE)
    assert '"age" (float64, numeric)' in text and "100 rows" in text
