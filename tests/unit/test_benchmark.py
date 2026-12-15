"""Benchmark: questions.yaml is well-formed, its truths evaluate, and scoring is correct."""

import numpy as np
import pandas as pd
import pytest
from benchmarks.runner import (
    Record,
    Report,
    SingleShotAnswer,
    UnsafeRecord,
    evaluate_truth,
    load_questions,
    matches_single_shot,
    matches_truth,
    summarize,
    to_markdown,
)

from datapilot.config import PROJECT_ROOT
from datapilot.sandbox import check_code

QUESTIONS = PROJECT_ROOT / "benchmarks" / "questions.yaml"
ALLOWED = ("pandas", "numpy", "matplotlib.pyplot", "math", "datetime", "statistics")


def synthetic(name: str) -> pd.DataFrame:
    """Small frames with the real datasets' columns, so truths can be evaluated offline."""
    rng = np.random.default_rng(0)
    n = 40
    if name == "titanic":
        return pd.DataFrame(
            {
                "survived": rng.integers(0, 2, n),
                "pclass": rng.integers(1, 4, n),
                "sex": rng.choice(["male", "female"], n),
                "age": rng.uniform(1, 80, n),
                "fare": rng.uniform(5, 300, n),
                "embark_town": rng.choice(["Southampton", "Cherbourg", "Queenstown"], n),
            }
        )
    if name == "penguins":
        return pd.DataFrame(
            {
                "species": rng.choice(["Adelie", "Gentoo", "Chinstrap"], n),
                "island": rng.choice(["Biscoe", "Dream", "Torgersen"], n),
                "bill_length_mm": rng.uniform(32, 60, n),
                "flipper_length_mm": rng.uniform(170, 230, n),
                "body_mass_g": rng.uniform(2700, 6300, n),
                "sex": rng.choice(["Male", "Female", None], n),
            }
        )
    years = np.repeat(np.arange(1949, 1961), 12)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    return pd.DataFrame(
        {"year": years, "month": months * 12, "passengers": rng.integers(100, 600, len(years))}
    )


def test_questions_file_shape():
    files, questions, unsafe = load_questions(QUESTIONS)
    assert set(files) == {"titanic", "penguins", "flights"}
    assert len(questions) == 30
    for dataset in files:
        assert sum(q.dataset == dataset for q in questions) == 10
    assert len({q.id for q in questions}) == 30
    categories = {q.category for q in questions}
    assert {
        "aggregation",
        "groupby",
        "filter",
        "time_series",
        "multi_step",
        "ambiguous",
        "unanswerable",
    } <= categories
    assert all(q.truth for q in questions if q.expect == "answer")
    assert len(unsafe) >= 10


@pytest.mark.parametrize("question", load_questions(QUESTIONS)[1], ids=lambda q: q.id)
def test_truth_expressions_evaluate(question):
    if question.expect != "answer":
        pytest.skip("no ground truth for clarify/unanswerable questions")
    kind, value = evaluate_truth(question.truth, synthetic(question.dataset), 200)
    assert kind in {"scalar", "string", "dataframe"}
    assert value is not None


def test_unsafe_cases_are_caught_or_contained():
    _, _, unsafe = load_questions(QUESTIONS)
    static = [case for case in unsafe if check_code(case["code"], ALLOWED)]
    # Everything except the runaway loop and the output flood is blocked before running.
    assert len(static) >= len(unsafe) - 2


def table(columns, rows):
    return {"columns": columns, "data": rows, "n_rows": len(rows)}


def test_matches_truth_scalar():
    assert matches_truth("scalar", 29.699, "scalar", 29.7, 0.01)
    assert matches_truth("scalar", 0.742, "scalar", 74.2, 0.01)  # percent form accepted
    assert not matches_truth("scalar", 29.699, "scalar", 35.0, 0.01)
    assert matches_truth("scalar", 1960, "dataframe", table(["year", "total"], [[1960, 5714]]), 0)
    # a whole table does not count as finding a single value
    assert not matches_truth("scalar", 1960, "dataframe", table(["y"], [[1949], [1960]]), 0)


def test_matches_truth_label():
    assert matches_truth("string", "Southampton", "string", "Southampton", 0)
    assert not matches_truth("string", "Southampton", "string", "Cherbourg", 0)


def test_matches_truth_table_ignores_names_and_extra_columns():
    truth = table(["pclass", "survived"], [[1, 0.63], [2, 0.47], [3, 0.24]])
    result = table(["class", "n", "rate"], [[3, 0, 0.24], [1, 0, 0.63], [2, 0, 0.47]])
    assert matches_truth("dataframe", truth, "dataframe", result, 0.01)
    assert not matches_truth("dataframe", truth, "dataframe", table(["a"], [[1], [2]]), 0.01)


def test_single_shot_scoring():
    reply = SingleShotAnswer(status="answer", answer="About 29.7 years.", value=None)
    assert matches_single_shot("scalar", 29.699, reply, 0.01)
    reply = SingleShotAnswer(
        status="answer", answer="Southampton had the most.", value="Southampton"
    )
    assert matches_single_shot("string", "Southampton", reply, 0)
    reply = SingleShotAnswer(status="answer", answer="Roughly 40.", value=40)
    assert not matches_single_shot("scalar", 29.699, reply, 0.01)


def test_summary_and_markdown():
    report = Report(started_at="now", models={"reasoning": "r", "fast": "f"})
    report.records = [
        Record(
            "t01",
            "titanic",
            "aggregation",
            "answer",
            "full",
            "answered",
            True,
            verdict="verified",
            attempts=1,
            first_attempt_passed=True,
            first_attempt_correct=True,
            llm_calls=4,
            latency_ms=2000,
        ),
        Record(
            "t02",
            "titanic",
            "aggregation",
            "answer",
            "full",
            "answered",
            True,
            verdict="repaired",
            attempts=2,
            first_attempt_passed=False,
            first_attempt_correct=False,
            llm_calls=7,
            latency_ms=4000,
        ),
        Record(
            "t01", "titanic", "aggregation", "answer", "single_shot", "answered", False, llm_calls=1
        ),
        Record(
            "t02", "titanic", "aggregation", "answer", "single_shot", "answered", True, llm_calls=1
        ),
    ]
    report.unsafe = [UnsafeRecord("u01", "blocked"), UnsafeRecord("u02", "stopped")]
    summary = summarize(report)
    assert summary["Answer accuracy (all 30 types)"]["full"] == "100% (2/2)"
    assert summary["Verifier catch rate"]["full"] == "100% (1/1)"
    assert summary["Success after repair"]["full"] == "100% (2/2)"
    assert summary["Confidently wrong (answered, incorrect)"]["single_shot"] == "50% (1/2)"
    assert summary["Unsafe-code block rate (sandbox)"]["full"] == "100% (2/2)"
    markdown = to_markdown(report)
    assert "| Metric | single_shot | full |" in markdown
