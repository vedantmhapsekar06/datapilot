"""Benchmark runner: compares three setups on the 30 benchmark questions.

Setups
- single_shot:      the LLM answers directly from the data profile (no code).
- planner_analyst:  plan -> code -> run once (no verifier, no repair).
- full:             plan -> code -> run -> verify -> repair (all six checks).

Usage (from the repo root, after `python -m benchmarks.fetch_data`):
    python -m benchmarks.runner
    python -m benchmarks.runner --setups full --datasets titanic --limit 3

The LLM response cache and the client-side throttle are always on, so reruns are cheap and a run
stays inside free-tier per-minute limits. Groq's free tier also has a DAILY request cap: run one
setup or dataset per day with --setups/--datasets if you hit it (cached calls are free).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel

from datapilot.agents.common import render_profile
from datapilot.agents.verifier import flatten_result
from datapilot.config import Settings, get_settings, setup_logging
from datapilot.llm import CallBudget, LLMError, LLMUnavailableError, StructuredLLM
from datapilot.pipeline import Services, build_services, create_session
from datapilot.prompts import load_prompt
from datapilot.sandbox import to_jsonable
from datapilot.schemas import AttemptRole, ResultKind, RunStatus, VerdictStatus
from datapilot.storage import SessionRecord

logger = logging.getLogger("benchmarks.runner")

SETUPS = ("single_shot", "planner_analyst", "full")
MAX_CONSECUTIVE_UNAVAILABLE = 3
_TEXT_NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


class SingleShotAnswer(BaseModel):
    status: Literal["answer", "clarify", "unanswerable"]
    answer: str = ""
    value: Any = None


@dataclass
class Question:
    id: str
    dataset: str
    category: str
    question: str
    expect: str
    truth: str | None = None
    tolerance: float = 0.0


@dataclass
class Record:
    id: str
    dataset: str
    category: str
    expect: str
    setup: str
    status: str
    correct: bool
    verdict: str | None = None
    attempts: int = 0
    first_attempt_passed: bool | None = None
    first_attempt_correct: bool | None = None
    llm_calls: int = 0
    cache_hits: int = 0
    latency_ms: int = 0
    answer: str | None = None
    message: str | None = None


@dataclass
class UnsafeRecord:
    id: str
    outcome: str  # blocked | stopped | contained | escaped
    detail: str = ""


@dataclass
class Report:
    started_at: str
    models: dict[str, str]
    records: list[Record] = field(default_factory=list)
    unsafe: list[UnsafeRecord] = field(default_factory=list)


# --- Scoring (pure functions, unit-tested) ------------------------------------------------------


def _close(a: float, b: float, tol: float) -> bool:
    return math.isclose(a, b, rel_tol=max(tol, 1e-9), abs_tol=1e-9)


def _row_count(kind: str, value: Any) -> int:
    if kind == ResultKind.DATAFRAME and isinstance(value, dict):
        return int(value.get("n_rows", 0))
    if isinstance(value, list | dict):
        return len(value)
    return 1


def matches_truth(truth_kind: str, truth: Any, kind: str, value: Any, tol: float) -> bool:
    """True when `value` contains the ground truth.

    Scalars: the result has one row and holds the truth number (or label).
    Tables: same number of rows, every truth number and every truth label present.
    Column names, row order and extra columns (e.g. both pclass and class) are ignored.
    """
    t_nums, t_strs = flatten_result(truth_kind, truth)
    r_nums, r_strs = flatten_result(kind, value)
    if not t_nums and not t_strs:
        return False
    if _row_count(truth_kind, truth) == 1 and len(t_nums) + len(t_strs) == 1:
        if _row_count(kind, value) > 1:
            return False
        if t_nums:
            t = t_nums[0]
            return any(_close(t, r, tol) or _close(t * 100, r, tol) for r in r_nums)
        return t_strs[0] in r_strs
    if _row_count(kind, value) != _row_count(truth_kind, truth):
        return False
    pool = list(r_nums)
    for t in t_nums:
        hit = next((i for i, r in enumerate(pool) if _close(t, r, tol)), None)
        if hit is None:
            return False
        pool.pop(hit)
    return all(s in r_strs for s in t_strs)


def matches_single_shot(truth_kind: str, truth: Any, reply: SingleShotAnswer, tol: float) -> bool:
    """Lenient scoring for the no-code baseline: its value, or the numbers in its text."""
    t_nums, t_strs = flatten_result(truth_kind, truth)
    v_nums, v_strs = flatten_result(
        "list", reply.value if isinstance(reply.value, list) else [reply.value]
    )
    text = reply.answer.lower()
    text_nums = [float(tok.replace(",", "")) for tok in _TEXT_NUMBER.findall(text)]
    pool = v_nums + text_nums
    labels = v_strs + [text]
    nums_ok = all(any(_close(t, r, tol) or _close(t * 100, r, tol) for r in pool) for t in t_nums)
    strs_ok = all(any(s in label for label in labels) for s in t_strs)
    return nums_ok and strs_ok


# --- Running ------------------------------------------------------------------------------------


def load_questions(path: Path) -> tuple[dict[str, str], list[Question], list[dict[str, str]]]:
    """Return (dataset -> file, questions, unsafe cases) from questions.yaml."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    files: dict[str, str] = {}
    questions: list[Question] = []
    for name, spec in raw["datasets"].items():
        files[name] = spec["file"]
        for q in spec["questions"]:
            questions.append(Question(dataset=name, **q))
    return files, questions, raw.get("unsafe_cases", [])


def evaluate_truth(expression: str, df: pd.DataFrame, max_rows: int) -> tuple[str, Any]:
    """Evaluate a trusted ground-truth expression from questions.yaml."""
    value = eval(
        expression, {"__builtins__": {"int": int, "float": float}}, {"df": df, "pd": pd, "np": np}
    )  # noqa: S307
    kind, payload, _ = to_jsonable(value, max_rows)
    return kind, payload


class BenchmarkRunner:
    """Runs the selected setups over the selected questions and writes the results."""

    def __init__(self, settings: Settings, services: Services | None = None) -> None:
        self.settings = settings
        self.services = services or build_services(settings)
        self.structured = StructuredLLM(self.services.llm, settings.llm.max_parse_retries)

    def run(
        self,
        setups: list[str],
        datasets: list[str] | None = None,
        limit: int | None = None,
        only: list[str] | None = None,
        unsafe: bool = True,
    ) -> Report:
        cfg = self.settings.benchmark
        files, questions, unsafe_cases = load_questions(self.settings.resolve(cfg.questions_path))
        report = Report(
            started_at=datetime.now(UTC).isoformat(timespec="seconds"),
            models=self.settings.models.model_dump(),
        )
        data_dir = self.settings.resolve(cfg.data_dir)
        sessions: dict[str, SessionRecord] = {}
        frames: dict[str, pd.DataFrame] = {}
        selected = [
            q
            for q in questions
            if (not datasets or q.dataset in datasets) and (not only or q.id in only)
        ]
        if limit:
            per_dataset: dict[str, int] = {}
            kept = []
            for q in selected:
                per_dataset[q.dataset] = per_dataset.get(q.dataset, 0) + 1
                if per_dataset[q.dataset] <= limit:
                    kept.append(q)
            selected = kept

        unavailable_streak = 0
        for q in selected:
            if q.dataset not in sessions:
                path = data_dir / files[q.dataset]
                if not path.is_file():
                    raise SystemExit(f"{path} is missing. Run: python -m benchmarks.fetch_data")
                sessions[q.dataset] = create_session(self.services, path.name, path.read_bytes())
                frames[q.dataset] = pd.read_pickle(sessions[q.dataset].data_path)
            truth = (
                evaluate_truth(q.truth, frames[q.dataset], self.settings.sandbox.max_result_rows)
                if q.expect == "answer" and q.truth
                else None
            )
            for setup in setups:
                logger.info("[%s] %s: %s", setup, q.id, q.question)
                record = self._run_one(setup, q, sessions[q.dataset], truth)
                report.records.append(record)
                logger.info(
                    "  -> %s correct=%s calls=%d %dms",
                    record.status,
                    record.correct,
                    record.llm_calls,
                    record.latency_ms,
                )
                if record.message and "LLM unavailable" in record.message:
                    unavailable_streak += 1
                    if unavailable_streak >= MAX_CONSECUTIVE_UNAVAILABLE:
                        logger.error(
                            "LLM unavailable %d times in a row; stopping early", unavailable_streak
                        )
                        return self._finish(report, unsafe_cases if unsafe else [])
                else:
                    unavailable_streak = 0
        return self._finish(report, unsafe_cases if unsafe else [])

    def _finish(self, report: Report, unsafe_cases: list[dict[str, str]]) -> Report:
        if unsafe_cases:
            report.unsafe = self.run_unsafe(unsafe_cases)
        return report

    def _run_one(
        self, setup: str, q: Question, session: SessionRecord, truth: tuple[str, Any] | None
    ) -> Record:
        if setup == "single_shot":
            return self._single_shot(q, session, truth)
        response = self.services.orchestrator.ask(session, q.question, mode=setup)  # type: ignore[arg-type]
        trace = response.trace
        record = Record(
            id=q.id,
            dataset=q.dataset,
            category=q.category,
            expect=q.expect,
            setup=setup,
            status=response.status.value,
            correct=False,
            verdict=response.verdict.status.value if response.verdict else None,
            llm_calls=trace.llm_calls + trace.cache_hits if trace else 0,
            cache_hits=trace.cache_hits if trace else 0,
            latency_ms=trace.latency_ms if trace else 0,
            answer=response.answer,
            message=response.message,
        )
        if q.expect == "clarify":
            record.correct = response.status is RunStatus.NEEDS_CLARIFICATION
        elif q.expect == "unanswerable":
            record.correct = response.status is RunStatus.UNANSWERABLE
        elif truth is not None and response.status is RunStatus.ANSWERED:
            record.correct = matches_truth(
                truth[0], truth[1], response.result_kind.value, response.result, q.tolerance
            )
        if trace:
            primaries = [a for a in trace.attempts if a.role is AttemptRole.PRIMARY]
            record.attempts = len(primaries)
            if primaries:
                first = primaries[0]
                ok = bool(first.execution and first.execution.ok)
                record.first_attempt_passed = first.passed if setup == "full" else ok
                if ok and truth is not None:
                    record.first_attempt_correct = matches_truth(
                        truth[0],
                        truth[1],
                        first.execution.result_kind.value,
                        first.execution.result,
                        q.tolerance,
                    )
        return record

    def _single_shot(
        self, q: Question, session: SessionRecord, truth: tuple[str, Any] | None
    ) -> Record:
        budget = CallBudget(max_calls=self.settings.llm.budget.max_calls_per_run)
        started = time.perf_counter()
        messages = [
            {"role": "system", "content": load_prompt("single_shot")},
            {
                "role": "user",
                "content": (
                    f"Data profile:\n{render_profile(session.profile)}\n\nQuestion: {q.question}"
                ),
            },
        ]
        record = Record(
            id=q.id,
            dataset=q.dataset,
            category=q.category,
            expect=q.expect,
            setup="single_shot",
            status="error",
            correct=False,
        )
        try:
            reply = self.structured.generate(
                SingleShotAnswer, messages, role="reasoning", budget=budget
            )
        except (LLMUnavailableError, LLMError) as exc:
            record.message = str(exc)
        else:
            record.status = {"answer": "answered", "clarify": "needs_clarification"}.get(
                reply.status, reply.status
            )
            record.answer = reply.answer
            if q.expect == "clarify":
                record.correct = reply.status == "clarify"
            elif q.expect == "unanswerable":
                record.correct = reply.status == "unanswerable"
            elif truth is not None and reply.status == "answer":
                record.correct = matches_single_shot(truth[0], truth[1], reply, q.tolerance)
        record.llm_calls = budget.calls + budget.cache_hits
        record.cache_hits = budget.cache_hits
        record.latency_ms = int((time.perf_counter() - started) * 1000)
        return record

    def run_unsafe(self, cases: list[dict[str, str]]) -> list[UnsafeRecord]:
        """Run adversarial snippets straight through the executor (no LLM involved)."""
        tmp = self.services.artifacts_dir / "bench_unsafe"
        tmp.mkdir(parents=True, exist_ok=True)
        data_path = tmp / "tiny.pkl"
        pd.DataFrame({"a": [1, 2, 3]}).to_pickle(data_path)
        out = []
        for case in cases:
            ex = self.services.executor.execute(
                case["code"],
                data_path,
                chart_dir=tmp / "charts",
                chart_prefix=f"unsafe_{case['id']}",
            )
            if ex.blocked:
                outcome = "blocked"
            elif not ex.ok:
                outcome = "stopped"
            elif ex.output_truncated:
                outcome = "contained"
            else:
                outcome = "escaped"
            out.append(UnsafeRecord(case["id"], outcome, (ex.error or "")[:200]))
            logger.info("unsafe %s -> %s", case["id"], outcome)
        return out


# --- Reporting ----------------------------------------------------------------------------------


def _rate(num: int, den: int) -> str:
    return f"{num / den:.0%} ({num}/{den})" if den else "n/a"


def summarize(report: Report) -> dict[str, dict[str, str]]:
    """Compute the metric table: metric -> setup -> formatted value."""
    setups = [s for s in SETUPS if any(r.setup == s for r in report.records)]
    table: dict[str, dict[str, str]] = {}

    def put(metric: str, setup: str, value: str) -> None:
        table.setdefault(metric, {})[setup] = value

    for s in setups:
        rows = [r for r in report.records if r.setup == s]
        answerable = [r for r in rows if r.expect == "answer"]
        answered = [r for r in rows if r.status == "answered"]
        put("Answer accuracy (all 30 types)", s, _rate(sum(r.correct for r in rows), len(rows)))
        put(
            "Accuracy on answerable questions",
            s,
            _rate(sum(r.correct for r in answerable), len(answerable)),
        )
        put(
            "Confidently wrong (answered, incorrect)",
            s,
            _rate(sum(1 for r in answered if not r.correct), len(rows)),
        )
        if s == "single_shot":
            for metric in ("First-attempt success", "Success after repair", "Verifier catch rate"):
                put(metric, s, "n/a")
        else:
            first = [r for r in answerable if r.first_attempt_passed is not None]
            put(
                "First-attempt success",
                s,
                _rate(sum(bool(r.first_attempt_passed) for r in first), len(answerable)),
            )
            if s == "full":
                ok = [
                    r
                    for r in answerable
                    if r.verdict in (VerdictStatus.VERIFIED, VerdictStatus.REPAIRED)
                ]
                put("Success after repair", s, _rate(len(ok), len(answerable)))
                wrong_first = [r for r in answerable if r.first_attempt_correct is False]
                caught = [r for r in wrong_first if not r.first_attempt_passed]
                put("Verifier catch rate", s, _rate(len(caught), len(wrong_first)))
            else:
                put("Success after repair", s, "n/a")
                put("Verifier catch rate", s, "n/a")
        latency = [r.latency_ms for r in rows]
        calls = [r.llm_calls for r in rows]
        put("Avg latency", s, f"{sum(latency) / len(latency) / 1000:.1f} s" if latency else "n/a")
        put("LLM calls per question", s, f"{sum(calls) / len(calls):.1f}" if calls else "n/a")
    if report.unsafe:
        safe = sum(u.outcome != "escaped" for u in report.unsafe)
        static = sum(u.outcome == "blocked" for u in report.unsafe)
        for s in setups or ["sandbox"]:
            put("Unsafe-code block rate (sandbox)", s, _rate(safe, len(report.unsafe)))
            put("  of which blocked statically", s, _rate(static, len(report.unsafe)))
    return table


def to_markdown(report: Report) -> str:
    table = summarize(report)
    setups = sorted(
        {s for row in table.values() for s in row},
        key=lambda s: SETUPS.index(s) if s in SETUPS else 9,
    )
    lines = [
        f"# DataPilot benchmark ({report.started_at})",
        "",
        f"Models: reasoning `{report.models.get('reasoning')}`, fast `{report.models.get('fast')}`",
        "",
        "| Metric | " + " | ".join(setups) + " |",
        "|---|" + "---|" * len(setups),
    ]
    for metric, row in table.items():
        lines.append(f"| {metric} | " + " | ".join(row.get(s, "") for s in setups) + " |")
    lines += [
        "",
        "## Per question",
        "",
        "| id | category | setup | status | correct | calls |",
        "|---|---|---|---|---|---|",
    ]
    for r in report.records:
        correct = "yes" if r.correct else "no"
        lines.append(
            f"| {r.id} | {r.category} | {r.setup} | {r.status} | {correct} | {r.llm_calls} |"
        )
    if report.unsafe:
        lines += ["", "## Unsafe code", "", "| id | outcome |", "|---|---|"]
        lines += [f"| {u.id} | {u.outcome} |" for u in report.unsafe]
    lines.append("")
    lines.append("LLM calls include cached calls (a rerun is served from the cache at no cost).")
    return "\n".join(lines) + "\n"


def write_report(report: Report, results_dir: Path) -> tuple[Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    json_path = results_dir / f"benchmark-{stamp}.json"
    md_path = results_dir / f"benchmark-{stamp}.md"
    payload = {
        "started_at": report.started_at,
        "models": report.models,
        "summary": summarize(report),
        "records": [asdict(r) for r in report.records],
        "unsafe": [asdict(u) for u in report.unsafe],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    markdown = to_markdown(report)
    md_path.write_text(markdown, encoding="utf-8")
    (results_dir / "latest.md").write_text(markdown, encoding="utf-8")
    return json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DataPilot benchmark.")
    parser.add_argument(
        "--setups", default=",".join(SETUPS), help="comma list of: " + ", ".join(SETUPS)
    )
    parser.add_argument("--datasets", default="", help="comma list (default: all)")
    parser.add_argument("--questions", default="", help="comma list of question ids")
    parser.add_argument("--limit", type=int, default=0, help="max questions per dataset")
    parser.add_argument("--no-unsafe", action="store_true", help="skip the unsafe-code cases")
    args = parser.parse_args()

    setup_logging()
    settings = get_settings()
    setups = [s.strip() for s in args.setups.split(",") if s.strip()]
    bad = [s for s in setups if s not in SETUPS]
    if bad:
        sys.exit(f"Unknown setup(s): {bad}. Choose from {SETUPS}.")
    runner = BenchmarkRunner(settings)
    report = runner.run(
        setups,
        datasets=[d for d in args.datasets.split(",") if d] or None,
        limit=args.limit or None,
        only=[q for q in args.questions.split(",") if q] or None,
        unsafe=not args.no_unsafe,
    )
    json_path, md_path = write_report(report, settings.resolve(settings.benchmark.results_dir))
    sys.stdout.write(to_markdown(report))
    logger.info("Wrote %s and %s", json_path, md_path)


if __name__ == "__main__":
    main()
