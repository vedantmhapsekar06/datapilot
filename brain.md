# brain.md: DataPilot project memory

> The source of truth for resuming this project in a new chat. Paste this file at the start of a
> new chat and treat it as authoritative. It never contains secrets, keys or private data.

## 1. Project summary and scope

**One-liner:** Upload a spreadsheet, ask a question in plain English, and get a chart and an
answer backed by code that actually ran and was verified against the data.

**Purpose:** a portfolio project for AI engineer roles. It shows agent orchestration, sandboxed
code execution, self-repair from real tracebacks, answer verification, observability and honest
limits.

**In scope (built):** CSV/XLSX upload with limits, data profiling, Planner/Analyst/Verifier agents
(plus a Narrator for wording), a sandboxed subprocess executor, a repair loop (max 3), Groq with
an Ollama fallback, rate-limit protection, a response cache, SQLite traces, a FastAPI +
vanilla-JS UI, a 30-question three-setup benchmark, and tests with a mocked LLM in CI.

**Out of scope (future work):** multi-file joins and SQL sources, auth and multi-user, streaming
progress, a Docker/VM executor, a warm sandbox pool, and an LLM-judged plan check.

## 2. Locked decisions

| # | Decision | Choice |
|---|----------|--------|
| 1 | Orchestration | Plain Python state machine: plan → code → run → verify → (repair → run → verify)* → answer. No LangGraph or agent frameworks. |
| 2 | LLM | `LLMProvider` ABC with `GroqProvider` (primary, `groq` SDK) and `OllamaProvider` (httpx). Models in `config.yaml` (`models.reasoning`, `models.fast`). Throttle, exponential backoff with jitter on 429/5xx, per-run call budget, on-disk cache keyed on a hash of (provider, model, prompt, options). Fall back to Ollama when it is enabled, else a clear error. |
| 3 | Structured output | JSON mode, then Pydantic validation, retrying up to N times with the validation error fed back. |
| 4 | Data profile | Per column: name, dtype, nulls, uniques, numeric min/max/mean, top 5 for categoricals. N sample rows (default 5, 0 = schema-only). Capped at 60 columns. Upload size and row count limits. Only the profile goes to the LLM. |
| 5 | Code contract | `df` in, `result` out (scalar, str, list, dict or DataFrame), charts via `save_chart(fig)`. Allowed imports: pandas, numpy, matplotlib.pyplot, math, datetime, statistics. The Analyst returns code only. |
| 6 | Sandbox | AST checks, then a `python -I` subprocess with scrubbed env, temp dir, restricted builtins, import hook, timeout, output cap, `RLIMIT_AS` where available. Data in as a pickle, result out as row-capped JSON. Documented as not a hard boundary. |
| 7 | Verifier | Ordered checks: static → execution → type → sanity → cross-check → grounding. Max 3 repairs. Verdicts `verified`, `repaired`, `could_not_verify`. |
| 8 | Planner | Returns a `Plan`, one clarifying question if the question is ambiguous, or `answerable: false` with a reason. |
| 9 | Schemas | Pydantic v2 in `schemas.py`: `ColumnProfile`, `DataProfile`, `Plan`, `CodeAttempt`, `ExecutionResult`, `CheckResult`, `Verdict`, `RunTrace`, `AnswerResponse` (+ API models). |
| 10 | Storage | SQLite tables `sessions`, `runs`, `attempts`. Full `RunTrace` JSON per run. |
| 11 | API | `GET /api/health`, `POST /api/sessions`, `POST /api/sessions/{id}/ask`, `GET /api/sessions/{id}/runs/{run_id}`, `GET /charts/{filename}`. |
| 12 | UI | Single page: upload + profile on the left, chat in the centre, answer cards with a verdict badge, chart, result table and collapsible trace. |
| 13 | Benchmark | Titanic, Penguins, Flights × 10 questions. Setups: single-shot, Planner+Analyst, full. JSON + Markdown output. |
| 14 | Stack | Python 3.11, FastAPI, Uvicorn, Pydantic v2, pandas, numpy, matplotlib, openpyxl, groq, httpx, PyYAML, python-dotenv, sqlite3, pytest, Ruff, pre-commit, GitHub Actions. |
| 15 | Repo | Public `vedantmhapsekar06/datapilot`, MIT, Conventional Commits, CI with a mocked LLM, tag `v1.0`. |

**Changes to the brief** (each a one-line flaw fix; details in `docs/DESIGN.md`):
- Grounding failures re-word the answer and then fall back to a template. They don't trigger a code repair, because only the prose was wrong.
- On a cross-check mismatch, the independent solution is also regenerated, so a wrong cross-check can't force a correct primary to change.
- If the independent solution never runs, the run returns `could_not_verify`, since there is nothing to verify against.
- The sandbox memory default is 2048 MB, because pandas + matplotlib need several hundred MB of address space under `RLIMIT_AS`.
- `agents/narrator.py` was added so answer wording (an LLM call) stays out of the deterministic verifier.

**Models (checked 2026-12-15 on console.groq.com/docs/models):** `reasoning =
openai/gpt-oss-120b`, `fast = openai/gpt-oss-20b`. The llama-3.x models were shut down for the
free tier on 2026-08-16. Re-check them if calls fail with "model not found".

## 3. Architecture and data flow

```
 Browser (web/)                 FastAPI (api/)                              Groq / Ollama
 upload ───────────────────────► pipeline/sessions: validate → load → profile → pickle → SQLite
 ask ──────────────────────────► pipeline/orchestrator
                                   PLAN    planner (reasoning) ── profile+question ─► LLM
                                     ├─ unanswerable → reason
                                     └─ ambiguous    → clarifying question
                                   loop ≤ 1+3:
                                     CODE   analyst (reasoning) ── plan+profile(+error) ─► LLM
                                     RUN    sandbox: AST → python -I runner.py (scrubbed env,
                                            temp dir, restricted builtins, timeout, caps)
                                     CHECK  static → execution → type → sanity
                                     CROSS  analyst cross-check mode → run → compare (tolerance)
                                     fail → feedback (real traceback / check msg) → next attempt
                                   ANSWER narrator (fast) → grounding (numbers ⊆ result) → template
                                   verdict: verified | repaired | could_not_verify
                                   store RunTrace (plan, attempts, checks, timings, LLM calls)
 answer card + trace ◄────────── AnswerResponse
 LLM calls: llm/client → cache → budget → throttle → provider → backoff+jitter → fallback
```

## 4. Folder map

```
datapilot/
├── brain.md                     this file
├── README.md                    pitch, architecture, verification, privacy, quickstart, benchmark table
├── LICENSE                      MIT
├── pyproject.toml               deps, dev extras, pytest (pythonpath=.), ruff config
├── config.yaml                  every tunable: models, llm limits, data, profile, sandbox, verifier, paths
├── .env.example                 GROQ_API_KEY= (placeholder only)
├── .gitignore / .gitattributes  venv, .env, caches, sqlite, .data/, .claude/; LF endings
├── .pre-commit-config.yaml      ruff check/format, private-key + yaml + size checks
├── .github/workflows/ci.yml     ruff, pytest (mocked LLM), gsk_ secret scan; push/PR/manual
├── docs/DESIGN.md               design rationale, threat model, changes to the brief
├── data/samples/SOURCES.md      dataset origins + licenses (CSVs fetched by benchmarks/fetch_data.py)
├── src/datapilot/
│   ├── __init__.py              version, DataPilotError
│   ├── __main__.py              `python -m datapilot` → uvicorn with config host/port
│   ├── config.py                Settings (frozen, extra=forbid), load_settings, get_settings, setup_logging
│   ├── schemas.py               all Pydantic models + enums
│   ├── llm/base.py              LLMProvider ABC, Message, CallBudget, error types
│   ├── llm/groq_provider.py     Groq SDK calls, error mapping, retry-after
│   ├── llm/ollama_provider.py   Ollama /api/chat via httpx
│   ├── llm/cache.py             SQLite response cache, cache_key()
│   ├── llm/client.py            LLMClient (cache, budget, RateLimiter, backoff+jitter, fallback)
│   ├── llm/structured.py        StructuredLLM (JSON → Pydantic, retry with error), extract_json
│   ├── llm/__init__.py          build_llm_client(settings)
│   ├── data/loader.py           validate_upload, load_table (CSV/XLSX, limits, column cleanup, dates)
│   ├── data/profiler.py         build_profile, column_kind
│   ├── sandbox/ast_checks.py    check_code: allowlist + blocklists
│   ├── sandbox/executor.py      Executor ABC, SubprocessExecutor
│   ├── sandbox/runner.py        standalone child process + to_jsonable/json_scalar (shared)
│   ├── agents/common.py         render_profile (compact text), extract_code
│   ├── agents/planner.py        Planner
│   ├── agents/analyst.py        Analyst (primary, repair, cross-check modes)
│   ├── agents/verifier.py       checks 1–6, results_match, grounding_check, feedback_for
│   ├── agents/narrator.py       Narrator (grounded wording, re-word, template fallback)
│   ├── pipeline/orchestrator.py Orchestrator state machine, to_response
│   ├── pipeline/sessions.py     Services container, build_services, create_session
│   ├── storage/db.py            Storage (sessions/runs/attempts), SessionRecord
│   ├── api/app.py               create_app factory, error handlers, static web
│   ├── api/routes.py            the 5 endpoints
│   └── prompts/                 planner, analyst, cross_check, narrator, single_shot (.txt) + loader
├── web/                         index.html, styles.css (light/dark), app.js (textContent only)
├── benchmarks/
│   ├── fetch_data.py            downloads the datasets in config, checks the columns
│   ├── questions.yaml           30 questions (truth expr + tolerance) + 12 unsafe snippets
│   ├── runner.py                BenchmarkRunner, scoring, summary, markdown/json writer
│   └── results/                 benchmark-*.json/.md, latest.md
└── tests/
    ├── conftest.py              temp settings, ScriptedProvider fake LLM, service/session factories
    ├── unit/                    config, schemas, data, llm, verifier, benchmark
    ├── sandbox/                 malicious cases, runtime layer with AST off, limits, serialisation
    └── integration/             full pipeline scenarios + HTTP API end to end
```

## 5. Conventions

- **Code:** Python 3.11, `src/` layout, `from __future__ import annotations`, type hints and
  docstrings on public functions, small modules. Ruff (E, F, W, I, B, UP, SIM), line length 100.
- **Naming:** `snake_case` modules and functions, `PascalCase` classes, `UPPER_SNAKE` constants.
  Interfaces are named by role (`LLMProvider`, `Executor`).
- **Config:** every tunable is in `config.yaml`, read via `get_settings()`. Unknown keys fail.
  Relative paths are resolved with `settings.resolve()`. Secrets come only from `.env`.
- **Errors:** deliberate errors subclass `DataPilotError` (`ConfigError`, `DataLoadError`,
  `LLMError` family). Failures inside a run (bad code, failed check, LLM unavailable) become data
  in `RunTrace` with status `error` or `could_not_verify`. The API never returns a stack trace.
- **Logging:** `logging.getLogger(__name__)`, configured once by `setup_logging()`. No prints
  (the benchmark CLI writes its table to stdout). Never log keys or raw rows.
- **Prompts:** `src/datapilot/prompts/*.txt`, each with rules, a strict output format and one
  example. Load them with `load_prompt(name)`.
- **Tests:** no network or key. The LLM is `ScriptedProvider` (replies per agent, detected from
  the system prompt). The real sandbox and SQLite are used in integration tests.
- **Commits:** Conventional Commits (`feat`, `fix`, `test`, `docs`, `ci`, `chore`, `refactor`)
  with a scope, e.g. `feat(sandbox): ...`.

## 6. Current status

**v1.0 feature-complete locally (2026-12-15).** Everything above is built. Locally, **178 tests
pass and 6 are skipped** (the clarify/unanswerable truth cases), and ruff is clean. The app was
smoke-tested in a browser: upload and profile work, the no-key error card is clean, and the
answer card and trace render correctly.

- History so far: Phase 1 (`v1.0-foundation`, commits `84662a2`, `8787cf4`) is on GitHub.
- **Not yet committed:** everything built after that. Use the commit sequence in section 9,
  then tag `v1.0`.
- **Not yet run:** the benchmark (needs a Groq key and the downloaded datasets), and CI on Linux
  for this code, which is the first test of the `RLIMIT_AS` path.

## 7. Next steps

1. Commit in the 8-commit sequence, push `main`, and tag `v1.0`. Start CI manually if the push
   doesn't trigger it.
2. Check that CI passes on Linux (sandbox memory limit, timeouts).
3. Put `GROQ_API_KEY` in `.env`, check the model names, then run `python -m benchmarks.fetch_data`.
4. Run the benchmark (split across days if the daily cap is hit) and fill in the README table and
   the benchmark log below.
5. Record a demo GIF into `docs/` and link it in the README.

## 8. Known issues and open questions

- **Push-triggered CI (investigated 2026-12-15):** the first three pushes started no runs. GitHub
  did process them (the Vercel app got check suites), but Actions created nothing and showed no
  workflow-file error. After `gh workflow disable ci.yml` + `gh workflow enable ci.yml`, a push
  with a new commit started CI on a temporary branch. A re-push of an existing commit still did
  not. The likely cause is a stale workflow registration from when the repo was created, but this
  is unproven. A push to `main` on 2026-12-15 then started CI by itself. If it recurs, repeat the disable/enable and
  start runs with `gh workflow run ci.yml --ref main`.
- **Groq free-tier caps:** about 10 RPM, 100 requests/day and 8K tokens/min per model (read from
  the docs on 2026-12-15, and the table had no plan label). A full benchmark needs about 250–350
  calls, so use `--setups`/`--datasets` and the cache.
- **The memory limit is not enforced on Windows.** On Linux it's an `RLIMIT_AS` address-space cap.
- **Verification is not proof.** Both solutions share the same plan and model, so a misread
  question can pass. The plan's `intent` is shown in the trace for a human check.
- Each sandbox run starts a new Python process (about 2 s on Windows). A warm worker pool is
  future work.
- The planner prompt's ambiguity threshold is a judgment call. Benchmark questions t09, p09 and
  f09 measure it.
- `gpt-oss` counts reasoning tokens in `max_tokens` (3000). Raise it if replies get cut off.
- The Ollama model names in config are suggestions; use whatever is pulled locally.
- The LICENSE holder is "Vedant Mhapsekar". Change it if a different name is wanted.

## 9. PowerShell cheat sheet

```powershell
# setup (once)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pre-commit install
Copy-Item .env.example .env          # add GROQ_API_KEY

# run the app  ->  http://127.0.0.1:8000
python -m datapilot
# or: uvicorn datapilot.api.app:create_app --factory --reload

# test and lint
pytest
ruff check .
ruff format .
pre-commit run --all-files

# benchmark
python -m benchmarks.fetch_data
python -m benchmarks.runner
python -m benchmarks.runner --setups full --datasets titanic --limit 3

# secret scan before pushing
git grep -nE "gsk_[A-Za-z0-9]{20,}"

# CI
gh workflow run ci.yml --ref main
gh run list --limit 5
```

**Initial v1.0 commit sequence** (on `main`, after Phase 1):

```powershell
git add pyproject.toml config.yaml .gitignore src/datapilot/__init__.py src/datapilot/config.py src/datapilot/schemas.py tests/unit/test_config.py tests/unit/test_schemas.py
git commit -m "feat(core): expand config and schemas for the full pipeline"
git add src/datapilot/llm
git commit -m "feat(llm): add Groq/Ollama providers, cache, throttled retrying client, structured output"
git add src/datapilot/data src/datapilot/sandbox
git commit -m "feat(sandbox): add loader, profiler, AST checks and subprocess executor"
git add src/datapilot/agents src/datapilot/prompts
git commit -m "feat(agents): add planner, analyst, verifier and narrator with prompts"
git add src/datapilot/pipeline src/datapilot/storage
git commit -m "feat(pipeline): add orchestrator repair loop and SQLite trace storage"
git add src/datapilot/api src/datapilot/__main__.py web
git commit -m "feat(api): add FastAPI app and single-page UI"
git add tests
git commit -m "test: add unit, sandbox and integration suites with a scripted LLM"
git add benchmarks data/samples/SOURCES.md docs README.md brain.md .github/workflows/ci.yml
git commit -m "docs: add benchmark harness, design notes, README and CI updates"
git tag -a v1.0 -m "DataPilot v1.0"
```

## 10. Benchmark log

| Date | Git ref | Models (reasoning / fast) | Setup | Accuracy | Confidently wrong | First-attempt | After repair | Catch rate | Unsafe blocked | Avg latency | Calls/q |
|---|---|---|---|---|---|---|---|---|---|---|---|
| | | | single_shot | | | n/a | n/a | n/a | | | |
| | | | planner_analyst | | | | n/a | n/a | | | |
| | | | full | | | | | | | | |
