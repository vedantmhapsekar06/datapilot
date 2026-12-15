# DataPilot

**Upload a spreadsheet, ask a question in plain English, and get a chart and an answer backed by
code that actually ran and was verified against the data.**

[![CI](https://github.com/vedantmhapsekar06/datapilot/actions/workflows/ci.yml/badge.svg)](https://github.com/vedantmhapsekar06/datapilot/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Most "chat with your data" tools trust whatever the LLM says. DataPilot doesn't. Three agents
plan, write pandas code, and **verify** the result: the code runs in a sandbox, is checked against
the data, is compared with an independent second solution, and the final sentence may only use
numbers that are actually in the result. When it cannot verify an answer, it says **"could not
verify"** and shows you why, instead of guessing.

![DataPilot dashboard: data profile on the left, a question and its verified answer table on the right](docs/images/dashboard.png)

---

## Contents

- [Screenshots](#screenshots)
- [How it works](#how-it-works)
- [The three agents](#the-three-agents)
- [How verification works](#how-verification-works)
- [Privacy: what is sent to the LLM](#privacy-what-is-sent-to-the-llm)
- [Sandbox and its limits](#sandbox-and-its-limits)
- [Run in 5 minutes](#run-in-5-minutes)
- [Configuration](#configuration)
- [Tests](#tests)
- [Benchmark](#benchmark)
- [Limitations](#limitations)
- [Future work](#future-work)
- [Project layout](#project-layout)

## Screenshots

These come from real runs on Groq (`gpt-oss-120b` and `gpt-oss-20b`), using the synthetic
[`data/samples/store_sales.csv`](data/samples/store_sales.csv) (144 rows of monthly sales by
region and product). Nothing in them is mocked.

**A chart answer.** The Analyst's code drew the chart and returned the data behind it. Every
number in the sentence was checked against that data.

![A verified grouped bar chart of revenue per product for each region, with the result table below it](docs/images/chart-answer.png)

**The execution trace behind that answer.** It shows the plan, the code that ran, the
independent cross-check solution and each of the six checks, with timings and LLM call counts.

<img src="docs/images/trace.png" alt="Execution trace: plan, primary and cross-check code, and the passed static, execution, type, sanity, cross-check and grounding checks" width="640">

**An ambiguous question.** DataPilot asks instead of guessing.

![The Planner asks whether "best product" means revenue, units sold or average price](docs/images/clarify.png)

## How it works

```mermaid
flowchart LR
    U[Upload CSV/XLSX] --> L[Loader + limits] --> P[Profiler]
    P -->|profile only| PL[Planner]
    Q[Question] --> PL
    PL -->|ambiguous| CQ[Clarifying question]
    PL -->|not answerable| NA[Explain why]
    PL -->|Plan| AN[Analyst: pandas code]
    AN --> S1{Static AST checks}
    S1 -->|pass| SB[Sandboxed subprocess]
    SB --> V[Verifier: execution, type, sanity]
    V -->|pass| X[Cross-check: independent 2nd solution]
    X -->|agree| N[Narrator: grounded answer]
    S1 -->|fail| R[Repair with real error]
    V -->|fail| R
    X -->|disagree| R
    R -->|max 3 repairs| AN
    R -->|budget spent| CNV[could_not_verify + trace]
    N --> A[Answer + chart + verdict + trace]
```

The orchestrator is a plain Python state machine (`plan → code → run → verify → (repair → run →
verify)* → answer`), with no agent framework, so every step is easy to follow and debug. Each run is stored
in SQLite with the plan, every code attempt, stdout/stderr, all check results, the verdict,
timings and the LLM-call count. The UI shows all of it as a collapsible trace.

## The three agents

| Agent | Input | Output | Model |
|---|---|---|---|
| **Planner** | question + data profile | `Plan`: intent, exact columns, steps, expected answer type (`number`/`table`/`chart`/`text`). Or one clarifying question if the question is ambiguous, or a reason if the data cannot answer it. | `models.reasoning` |
| **Analyst** | plan + profile (+ the real error on repair) | Python code only, following a strict contract: `df` in, `result` out, charts via `save_chart(fig)` | `models.reasoning` |
| **Verifier** | code, execution result, plan, profile | Six ordered checks; any failure goes back to the Analyst with the real traceback or check message | deterministic, plus the Analyst for the cross-check |

A small **Narrator** step (the `models.fast` model) words the final answer from the verified
`result`. Every agent returns a validated Pydantic model. Malformed JSON is re-requested with
the validation error fed back.

## How verification works

"The code ran" and "the answer is correct" are kept separate. Checks run in this order:

1. **Static**: AST checks reject imports outside the allowlist, `eval`/`exec`/`open`/`__import__`,
   dunder access, and pandas/numpy file IO, before anything runs.
2. **Execution**: the subprocess exited cleanly within the timeout and assigned `result`.
3. **Type**: `result` matches the plan (one number for `number`, a table for `table`, a saved
   figure for `chart`).
4. **Data sanity**: referenced columns exist, and the result is not empty or all-NaN. A mean,
   median, min or max lies within the column's observed range, a count is no larger than the row
   count, and a table has no more rows than the data.
5. **Cross-check**: the Analyst writes a *second* solution with a different pandas approach (e.g.
   boolean masks instead of `groupby`). Results must agree within `verifier.rel_tol`. On a
   mismatch, *both* solutions are challenged on the next attempt; neither is assumed right.
6. **Grounding**: every number in the final sentence must appear in `result` (allowing rounding,
   and `38.4%` for `0.384`). If the wording keeps inventing numbers, a deterministic template
   built from the result is used instead.

Verdicts: **verified** (passed first time), **repaired** (passed after a repair), or
**could not verify** (returned with the full trace, never a confident guess). There are at most
three repairs (`verifier.max_repair_attempts`).

## Privacy: what is sent to the LLM

**Only the data profile is sent, never the file.** The profile holds column names and dtypes,
null and unique counts, numeric min/max/mean, the top 5 values of categorical columns, and
`profile.sample_rows` example rows (default 5). Long strings are truncated, and the profile is
capped at 60 columns.

- Set `profile.sample_rows: 0` in `config.yaml` for schema-and-statistics only.
- Results computed by your code (e.g. a grouped table) are sent to the `fast` model to word the
  answer. Those are aggregates you asked for, but they are still derived from your data.
- With Groq, the profile goes to Groq's API under their terms. For fully local use, set
  `llm.primary: ollama`.

## Sandbox and its limits

Generated code runs with layered defences:

1. AST blocklist and import allowlist (`pandas`, `numpy`, `matplotlib.pyplot`, `math`,
   `datetime`, `statistics`), plus blocks on risky submodules such as `numpy.ctypeslib` and
   `pandas.io`.
2. A separate `python -I` subprocess with a scrubbed environment (no API keys, no `PYTHONPATH`).
3. A fresh temporary working directory, deleted afterwards.
4. Restricted builtins inside the child, and an import hook that enforces the allowlist again at
   runtime.
5. A wall-clock timeout, a cap on captured output, and DataFrame results capped by row count.
6. A memory limit through `resource.RLIMIT_AS` on Linux. **On Windows the memory limit is not
   enforced** (the `resource` module does not exist there).

> **This is layered defence, not a hard security boundary.** Python cannot be fully sandboxed
> in-process or with a plain subprocess. A determined attacker who controls the code may find an
> escape the blocklist misses. Do not expose DataPilot as a public service on untrusted input
> without stronger isolation: a Docker container with no network and a read-only filesystem, or
> a gVisor/Firecracker VM.

## Run in 5 minutes

Requires Python 3.11 and a free Groq API key from <https://console.groq.com/keys>. Alternatively,
use [Ollama](https://ollama.com) locally.

```powershell
git clone https://github.com/vedantmhapsekar06/datapilot.git
cd datapilot
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
notepad .env                      # set GROQ_API_KEY=... and save
python -m benchmarks.fetch_data   # optional: downloads titanic/penguins/flights into data/samples
python -m datapilot               # then open http://127.0.0.1:8000
```

Upload `data/samples/titanic.csv` and try:

- *What share of female passengers survived?*
- *Plot the number of passengers in each pclass as a bar chart.*
- *Who were the best passengers?* (expect a clarifying question)

> Model names change. Before the first run, check the two model IDs in `config.yaml` (`models:`)
> against <https://console.groq.com/docs/models>.

**Ollama instead of Groq:** run `ollama pull qwen2.5-coder:7b` and `ollama pull llama3.2:3b`.
Then set `ollama.enabled: true`, and either `llm.primary: ollama` or keep Groq primary with
Ollama as the fallback.

## Configuration

Everything tunable is in [`config.yaml`](config.yaml). Unknown keys fail at startup, so typos
can't hide.

| Section | What it controls |
|---|---|
| `models` | Groq model IDs for `reasoning` and `fast` |
| `llm` | temperature, max tokens, timeout, parse retries, throttle (`requests_per_minute`), backoff, per-question call budget, response cache |
| `ollama` | local fallback URL and models |
| `data` | upload size, max rows, allowed extensions |
| `profile` | sample rows (0 = schema only), column cap, top values |
| `sandbox` | timeout, output cap, memory cap, result row cap, allowed imports |
| `verifier` | repair attempts, cross-check on/off and tolerances, grounding tolerance |
| `storage`, `api`, `benchmark` | paths, host/port, benchmark datasets |

Secrets live only in `.env` (`GROQ_API_KEY`). `config.yaml` is rejected if it contains a key.

**Free-tier protection:** a client-side throttle, exponential backoff with jitter on 429/5xx
(honouring `retry-after`), a per-question call budget, and an on-disk SQLite response cache keyed
on a hash of (provider, model, prompt, options). When Groq is exhausted, DataPilot falls back to
Ollama if it is enabled; otherwise it returns a clear error.

## Tests

```powershell
pytest                    # 184 tests (6 skipped by design), ~2 min, no API key or network needed
ruff check .
ruff format --check .
```

- **Unit:** config, schemas, loader and profiler, LLM client (retry, backoff, fallback,
  budget), cache, structured-output retry, every verifier check, and benchmark scoring.
- **Sandbox:** 22 malicious snippets blocked statically, the runtime defences tested with the AST
  layer switched off, an infinite loop, a huge output, environment scrubbing, and chart saving.
- **Integration:** the full pipeline with a scripted fake LLM and the real sandbox. It covers
  first-attempt success, repair from a real traceback, a cross-check mismatch, `could_not_verify`,
  clarification, unanswerable questions, blocked unsafe code, and the HTTP API end to end
  including charts.

CI (GitHub Actions) runs ruff, pytest and a `gsk_` secret scan on every push and pull request,
with the LLM mocked.

## Benchmark

30 questions over 3 public datasets (Titanic, Palmer Penguins, Seaborn flights), 10 each. They
cover aggregation, group-by, filtering, time series, multi-step, charts, ambiguous and
unanswerable questions. Each answerable question has a ground-truth pandas expression and a
tolerance in [`benchmarks/questions.yaml`](benchmarks/questions.yaml).

Three setups are compared:

- **Single-shot LLM**: answers directly from the profile, with no code.
- **Planner + Analyst**: plans, writes code, and runs it once with no verification.
- **Full DataPilot**: Planner + Analyst + Verifier, with repairs.

```powershell
python -m benchmarks.fetch_data
python -m benchmarks.runner                                    # all setups
python -m benchmarks.runner --setups full --datasets titanic   # a slice
```

Results go to `benchmarks/results/` as JSON and Markdown (`latest.md`).

| Metric | Single-shot | Planner + Analyst | Full DataPilot |
|---|---|---|---|
| Answer accuracy (30 questions) | `{{SS_ACC}}` | `{{PA_ACC}}` | `{{FULL_ACC}}` |
| Confidently wrong answers | `{{SS_WRONG}}` | `{{PA_WRONG}}` | `{{FULL_WRONG}}` |
| First-attempt success | n/a | `{{PA_FIRST}}` | `{{FULL_FIRST}}` |
| Success after repair | n/a | n/a | `{{FULL_REPAIR}}` |
| Verifier catch rate (wrong first attempts caught) | n/a | n/a | `{{FULL_CATCH}}` |
| Unsafe-code block rate (12 adversarial snippets) | `{{UNSAFE}}` | `{{UNSAFE}}` | `{{UNSAFE}}` |
| Avg latency per question | `{{SS_LAT}}` | `{{PA_LAT}}` | `{{FULL_LAT}}` |
| LLM calls per question | `{{SS_CALLS}}` | `{{PA_CALLS}}` | `{{FULL_CALLS}}` |

Models: `{{REASONING_MODEL}}` / `{{FAST_MODEL}}`, run on `{{DATE}}`.

**Fine print:**
- Groq's free tier also has a daily request cap, and a full three-setup run needs roughly 250–350
  LLM calls. Run one setup or dataset per day with `--setups` or `--datasets`; cached calls cost
  nothing on a rerun.
- Scoring is automatic and somewhat lenient. Column names, row order and extra columns are
  ignored, and a fraction is accepted where a percentage was expected.
- 30 questions is a small sample. Treat the numbers as indicative, not as a leaderboard.

## Limitations

- **Not a security boundary** (see [Sandbox and its limits](#sandbox-and-its-limits)), and there
  is no memory cap on Windows.
- **Verification is evidence, not proof.** Two solutions written by the same model can share the
  same misreading of a question, and sanity checks catch only implausible results. A verified
  answer is much more trustworthy, not guaranteed.
- **One table per session.** There are no joins across files and no SQL sources.
- **Free-tier limits.** Each question takes about 4–10 LLM calls, with up to 16 allowed per
  question by default. Heavy use hits Groq's per-minute and per-day caps.
- **Profile-only planning.** The planner sees statistics and a few sample rows, so questions about
  rare values may need the exact spelling. Use the profile's top values as a guide.
- Each sandbox run starts a fresh Python process (about 1–2 s for pandas and matplotlib imports),
  so latency is dominated by process start-up and LLM calls.
- No authentication and no multi-user isolation. It's built for local use.

## Future work

- A Docker/gVisor executor backend behind the same `Executor` interface.
- A warm sandbox worker pool to cut process start-up time.
- Multi-table sessions and SQL sources.
- Streaming progress (plan, code, verify) to the UI over server-sent events.
- An LLM-judged semantic check of the plan against the question.
- A larger benchmark with human-labelled ambiguity.

## Project layout

```
src/datapilot/
  config.py        validated settings from config.yaml + .env
  schemas.py       every Pydantic model (profile, plan, attempts, verdict, trace, API)
  llm/             provider interface, Groq, Ollama, cache, throttled client, structured output
  data/            loader (limits) and profiler
  sandbox/         AST checks, subprocess executor, standalone child runner
  agents/          planner, analyst, verifier, narrator
  pipeline/        orchestrator state machine, sessions, service wiring
  storage/         SQLite sessions, runs, attempts
  api/             FastAPI app factory and routes
  prompts/         agent prompts as text files
web/               single-page UI (vanilla HTML/CSS/JS)
benchmarks/        fetch_data.py, questions.yaml, runner.py, results/
tests/             unit/, sandbox/, integration/
docs/DESIGN.md     design notes and trade-offs
```

## License

[MIT](LICENSE)
