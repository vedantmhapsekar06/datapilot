# brain.md: DataPilot project memory

> The source of truth for resuming this project in a new chat. Paste this file at the start of a
> new chat. It never contains secrets, keys or private data.

## 1. Project summary and scope

**One-liner:** Upload a spreadsheet, ask a question in plain English, and get a chart and an
answer backed by code that actually ran and was verified against the data.

**Purpose:** a portfolio project for AI engineer roles. It should show agent orchestration,
sandboxed code execution, self-repair, verification, observability and honest limits.

**In scope:** CSV/XLSX upload, data profiling, Planner/Analyst/Verifier agents, a sandboxed
executor, a repair loop (max 3), a SQLite trace store, a FastAPI + vanilla JS UI, a 30-question
benchmark, CI with a mocked LLM.

**Out of scope (future work only):** multi-file joins, databases as sources, auth/multi-user,
streaming answers, fine-tuning, Docker-only sandbox.

**Working rules:** one phase at a time, and start the next only when the user says "next".
Windows PowerShell commands. Config-driven, no hardcoded models or limits. Fully free stack. No
secrets in the repo or in history.

## 2. Locked decisions

| # | Decision | Choice | Reason |
|---|----------|--------|--------|
| 1 | Orchestration | Plain Python state machine (plan → code → run → verify → repair), no LangGraph | Linear flow with one loop, fewer dependencies, easier to debug and explain |
| 2 | Sandbox | Subprocess runner in a temp dir with scrubbed env, AST blocklist, restricted builtins, timeout, output-size cap. Memory limit via `resource` where available (Linux/hosted), best-effort on Windows. Docker backend optional via config if DevFlow's executor is adopted | Works on Windows and on free hosts that don't allow Docker |
| 3 | LLM | `LLMProvider` interface. Groq (free tier) primary, Ollama local fallback. Models set in `config.yaml` | Fast repair loop, free, switchable |
| 4 | Data profile | Columns, dtypes, null counts, unique counts, numeric min/max/mean, top 5 values for categoricals, N sample rows (config, default 5, 0 = schema-only), capped at 60 columns | Enough for planning, minimal data leaves the machine |
| 5 | Code contract | Input `df`. Final answer assigned to `result` (scalar, str, list, dict or DataFrame). Charts via a provided `save_chart(fig)` helper. Allowed imports: pandas, numpy, matplotlib.pyplot, math, datetime, statistics | Predictable, easy to check statically and at runtime |
| 6 | Verifier | Six ordered checks (below). Verdicts: `verified`, `repaired`, `could_not_verify`. Max 3 repair attempts | Honest failure beats a confident wrong answer |
| 7 | Schemas | Pydantic v2: `DataProfile`, `Plan`, `CodeAttempt`, `ExecutionResult`, `Verdict`, `RunTrace`, `AnswerResponse` in `schemas.py` | One place, validated everywhere |
| 8 | Folder structure | See section 4 | Compact, no single-file folders |
| 9 | API and UI | Simple FastAPI + vanilla JS | Simple, few moving parts |
| 10 | Benchmark | Titanic, Palmer Penguins, Seaborn flights (time series). 10 questions each, 30 total. Three-way comparison | Public data, covers all question types |
| 11 | Repo | Public `datapilot`, MIT license, branches `phase-N-name`, tag per phase, GitHub Actions CI with mocked LLM | Looks like real engineering history |

**Verifier checks, in order** (any failure goes back to the Analyst with the real traceback or
the failed-check message):
1. Static: AST safety checks pass before execution.
2. Execution: clean exit, within the timeout, `result` exists.
3. Type: `result` matches `Plan.expected_answer_type`.
4. Data sanity: referenced columns exist, result not empty or all-NaN, row counts plausible
   against the profile, numbers within observed column ranges where that makes sense.
5. Cross-check (`verifier.cross_check`, default on): the Analyst writes a second solution with a
   different pandas approach. The two results must match within `verifier.rel_tol`/`abs_tol`.
6. Grounding: the answer text is generated from `result`, and every number in it must appear in
   `result` (within `verifier.grounding_rel_tol`).

After 3 failed repairs the run returns `could_not_verify` with the trace instead of a guess.

**Agents:** the Planner (question + profile → `Plan`, or one clarifying question if ambiguous),
the Analyst (`Plan` + profile → code only), and the Verifier (the checks above).

**Model choice (Phase 1, from Groq docs read 2026-12-15):** `models.reasoning =
openai/gpt-oss-120b`, `models.fast = openai/gpt-oss-20b`. Both are production models with
strict structured-output support and a 131K context. The `llama-3.x` models were shut down for
the free tier on 2026-08-16. Re-check the Groq docs if calls start failing with "model not
found".

## 3. Architecture and data flow

```
 Browser (web/)                FastAPI (api/)                         Groq / Ollama
 ─────────────                 ──────────────                         ─────────────
 upload file ───────────────▶ data/loader ─▶ data/profiler ─▶ DataProfile
 ask question ──────────────▶ pipeline/orchestrator
                                 │
                                 ├─ PLAN    agents/planner ── profile + question ──▶ LLM (reasoning)
                                 │            └─ ambiguous? ──▶ return clarifying question
                                 ├─ CODE    agents/analyst ── plan + profile ───────▶ LLM (reasoning)
                                 ├─ RUN     sandbox/ast_checks ─▶ sandbox/executor (subprocess,
                                 │            temp dir, scrubbed env, timeout, output cap)
                                 ├─ VERIFY  agents/verifier: static → exec → type → sanity
                                 │            → cross-check (2nd solution) → grounding
                                 │            └─ fail? ── traceback/check msg ──▶ back to CODE (≤3)
                                 └─ ANSWER  wording from `result` ──────────────────▶ LLM (fast)
                                 │
                              storage/ (SQLite): session, RunTrace, attempts, verdicts
 trace view ◀──────────────── AnswerResponse (answer, chart, code, verdict, trace)
```

All LLM calls go through `llm/`: provider interface → throttle → cache (prompt hash) → retry
with backoff and jitter on 429/5xx → per-run call budget → Ollama fallback if configured →
structured-output parse with retry. Only the `DataProfile` is sent to the LLM, never the file.

## 4. Folder map

```
datapilot/
├── brain.md                  this file
├── README.md, LICENSE (MIT), pyproject.toml
├── config.yaml               models, limits, timeouts, paths (no secrets)
├── .env.example              GROQ_API_KEY= placeholder only
├── .gitignore, .gitattributes, .pre-commit-config.yaml
├── .github/workflows/ci.yml  ruff + pytest, LLM mocked
├── docs/                     DESIGN.md, architecture diagram, demo GIF        (Phase 8)
├── data/samples/             small public CSVs + SOURCES.md
├── src/datapilot/
│   ├── __init__.py           version, DataPilotError base
│   ├── config.py             Settings (validated), load_settings, get_settings, setup_logging
│   ├── schemas.py            all Pydantic models
│   ├── llm/                  provider interface, Groq, Ollama, structured output, cache (Phase 2)
│   ├── data/                 loader + profiler                                   (Phase 3)
│   ├── sandbox/              AST checks + executor                               (Phase 4)
│   ├── agents/               planner, analyst, verifier                          (Phase 5)
│   ├── pipeline/             orchestrator + repair loop                          (Phase 6)
│   ├── storage/              SQLite sessions, runs, traces                       (Phase 6)
│   ├── api/                  FastAPI app + routes                                (Phase 7)
│   └── prompts/              agent prompts as .txt files                         (Phase 5)
├── web/                      index.html, app.js, styles.css                      (Phase 7)
├── benchmarks/               datasets, questions.yaml, runner, results           (Phase 8)
└── tests/
    ├── unit/                 test_config.py, test_schemas.py
    ├── sandbox/              malicious-code cases                                (Phase 4)
    └── integration/          pipeline with a mocked LLM                          (Phase 6)
```

A folder is created only when it gets its first real files, which keeps empty folders out of git.

## 5. Conventions

- **Python:** 3.11, `src/` layout, `from __future__ import annotations`, type hints everywhere.
- **Naming:** modules `snake_case.py`, classes `PascalCase`, constants `UPPER_SNAKE`. Interfaces
  are named for the role (`LLMProvider`, `Executor`, `StructuredLLM`, `BenchmarkRunner`).
- **Config:** every tunable lives in `config.yaml` and is read via `get_settings()`. Unknown keys
  fail validation. Relative paths resolve against the config file's folder via
  `settings.resolve(path)`. Secrets come only from the environment (`.env`), and `config.yaml` is
  refused if it contains `groq_api_key`. Config key groups are `app`, `models`, `llm`
  (`rate_limit`, `budget`, `cache`), `groq`, `ollama`, `data`, `profile`, `sandbox`, `verifier`,
  `storage`, `api` and `benchmark`.
- **Schemas:** every agent returns a validated Pydantic model, and models use `extra="forbid"`.
  Enums are `StrEnum`.
- **Errors:** all deliberate errors subclass `datapilot.DataPilotError` (for example
  `ConfigError`). Expected failures inside a run (bad code, failed check) are data recorded in
  `RunTrace`, not exceptions. Exceptions are for broken infrastructure.
- **Logging:** stdlib `logging`, one logger per module (`logging.getLogger(__name__)`),
  configured once via `setup_logging()`. Never log secrets, API keys or raw data rows.
- **Commits:** Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`, `ci:`,
  `refactor:`). One branch per phase (`phase-N-name`), merged to `main`, tagged `vN.0-name`.
- **Tests:** pytest. The LLM is always mocked in CI, and no test needs network or a key.
- **Lint:** ruff (check + format), line length 100, enforced by pre-commit and CI.

## 6. Current status

**Phase 1 (foundation): done, not yet committed.** Branch `phase-1-foundation` exists locally
with every file staged. No GitHub remote yet.
- Repo scaffold: pyproject (hatchling, deps and dev extras), MIT LICENSE, README stub,
  .gitignore, .gitattributes, .env.example, pre-commit (ruff, private-key detection, yaml
  checks), and GitHub Actions CI.
- `config.yaml` with every section. `config.py` loads it into frozen Pydantic sections, rejects
  unknown keys and secrets in YAML, and reads `GROQ_API_KEY` from env as `SecretStr`.
- `schemas.py` defines all locked models plus supporting enums (`AnswerType`, `ColumnKind`,
  `CheckName`, `VerdictStatus`, `RunStatus`, `ResultKind`, `AttemptRole`). Validators enforce
  that an ambiguous plan has a clarifying question, that a verified or repaired verdict has every
  check passing, and that `could_not_verify` has a reason.
- 18 unit tests pass. Ruff is clean, and pre-commit passes on all files.

**Proposed phase plan** (Phase 8 is fixed by the brief; the rest is a proposal, awaiting the
user's OK):
1. Foundation: scaffold, config, schemas, CI, brain.md ✅
2. LLM layer: `LLMProvider`, Groq, Ollama, throttle, backoff, budget, cache, `StructuredLLM`
   (needs DevFlow `llm/structured.py`)
3. Data: loader (CSV/XLSX, size limits) + profiler + sample datasets
4. Sandbox: AST checks, restricted builtins, `Executor` (needs DevFlow `sandbox/executor.py`),
   malicious-code tests
5. Agents + prompts: Planner, Analyst, Verifier checks
6. Pipeline + storage: state machine, repair loop, RunTrace in SQLite, integration tests
7. API + UI: FastAPI routes, vanilla JS upload/ask/trace view
8. Benchmark + docs + optional hosting (needs DevFlow `benchmarks/runner.py`)

## 7. Next step

1. The user commits Phase 1 on `phase-1-foundation`, creates the public GitHub repo, pushes,
   merges to `main` and tags `v1.0-foundation`.
2. The user says "next" to start Phase 2, the LLM layer. Before writing `llm/structured.py`, ask
   the user to paste DevFlow's version.

## 8. Open questions and known issues

- **Groq free-tier limits are tight (the real constraint).** The docs show about 10 RPM, 100
  requests/day, 8K tokens/min and 200K tokens/day per model. One question costs about 3
  reasoning calls (plan, code, cross-check) plus 1 fast call, and up to about 9 with repairs. So
  around 25–30 questions a day fit on `gpt-oss-120b`, and the 90-run benchmark (30 questions × 3
  conditions) will not fit in one day. Options: rely on the cache and spread runs over days, run
  the benchmark on Ollama, or move the cross-check to `models.fast`. **Needs a decision before
  Phase 8.**
- **8K tokens/minute** means the profile plus prompt must stay small. A 60-column profile with
  top-5 values and 5 sample rows may reach about 3–4K tokens. The profiler (Phase 3) should
  report a token estimate and truncate long string values.
- The rate-limit table on the Groq page had no plan label. Treating the 10 RPM values as free
  tier is an inference, so check the console's own limits page once the key exists.
- **The "three-way comparison" in the benchmark is not defined yet.** Proposal: (a) LLM answers
  directly from the profile with no code, (b) code generated and run once with no verifier, and
  (c) full DataPilot. Confirm before Phase 8.
- The Ollama default models in `config.yaml` are placeholders. Set them to whatever is pulled
  locally.
- The LICENSE holder is "Vedant Mhapsekar". Change it if a different name is wanted.

## 9. PowerShell cheat sheet

```powershell
# setup (once)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pre-commit install
Copy-Item .env.example .env        # then add GROQ_API_KEY to .env

# test and lint
pytest
ruff check .
ruff format .
pre-commit run --all-files

# git, per phase
git checkout -b phase-N-name
git add -A; git commit -m "feat: ..."
git push -u origin phase-N-name
git tag vN.0-name; git push origin vN.0-name

# run the app (Phase 7+)
uvicorn datapilot.api.app:app --reload

# benchmark (Phase 8+)
python -m benchmarks.runner
```

## 10. Benchmark log

No runs yet. Each entry will record the date, git tag, models, condition, accuracy, verified
rate, repair rate, `could_not_verify` rate, mean latency and mean LLM calls.

## 11. DevFlow reuse notes

DevFlow is the user's earlier project. Three pieces get adopted behind clean interfaces. The
user pastes DevFlow's version first, and nothing about its internals is assumed.

| DevFlow file | DataPilot interface | Phase | Status |
|---|---|---|---|
| `llm/structured.py` | `StructuredLLM` | 2 | waiting for paste |
| `sandbox/executor.py` | `Executor` (subprocess, optional docker backend) | 4 | waiting for paste |
| `benchmarks/runner.py` | `BenchmarkRunner` | 8 | waiting for paste |
