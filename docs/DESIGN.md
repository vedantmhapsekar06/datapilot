# DataPilot design notes

This document explains *why* DataPilot is built the way it is. For setup and usage, see the
[README](../README.md). For the living project state, see [brain.md](../brain.md).

## Goals

1. Answers must be **backed by code that ran** on the real data, not by the LLM's recollection.
2. **"Ran" is not "correct."** An answer is accepted only after independent checks.
3. **Fail honestly.** When checks keep failing, return `could_not_verify` with the evidence.
4. **Minimal data exposure.** The LLM sees a profile, never the file.
5. **Free to run.** Groq's free tier or local Ollama, with protection for small rate limits.

## Architecture

```
                 ┌───────────── web/ (vanilla JS) ─────────────┐
                 │ upload │ profile │ chat │ verdict │ trace    │
                 └───┬─────────────────────┬────────────────────┘
                     │ POST /api/sessions  │ POST /api/sessions/{id}/ask
                     ▼                     ▼
 api/routes.py ── pipeline/sessions.py   pipeline/orchestrator.py ──► storage/db.py (SQLite)
                     │                     │
            data/loader.py           ┌─────┴──────────────────────────────────────────┐
            data/profiler.py         │ PLAN    agents/planner  ─┐                     │
                     │               │ CODE    agents/analyst  ─┤ llm/client.py       │
               DataProfile ─────────►│ VERIFY  agents/verifier  │  throttle, cache,   │
                                     │ CROSS   agents/analyst  ─┤  backoff, budget,   │
                                     │ ANSWER  agents/narrator ─┘  fallback           │
                                     │ RUN     sandbox/executor ──► python -I runner.py │
                                     └────────────────────────────────────────────────┘
```

### The state machine

`Orchestrator._run` is an ordinary loop, not a graph framework:

```
plan
 ├─ not answerable → UNANSWERABLE (reason)
 ├─ ambiguous      → NEEDS_CLARIFICATION (one question)
 └─ for attempt in 1..(1 + max_repair_attempts):
        code  ← analyst(plan, profile, feedback, previous_code)
        exec  ← sandbox(code)
        pre   ← static → execution → type → sanity        (stop at first failure)
        cross ← independent solution (built once, rebuilt only when challenged)
        if any failed: feedback ← real traceback / check message; continue
        answer, grounding ← narrator(result)               (re-word, then template)
        verdict ← verified (attempt 1) | repaired (attempt > 1)
 → could_not_verify (last failure, full trace)
```

**Why not LangGraph?** There is one loop and one branch point. A framework would add
dependencies, hide control flow, and make the trace harder to explain, without adding anything.

## Verification design

| # | Check | Catches | Cost |
|---|---|---|---|
| 1 | Static AST | unsafe or forbidden code | free |
| 2 | Execution | exceptions, timeouts, missing `result` | 1 sandbox run |
| 3 | Type | the plan asked for a number, the code returned a table | free |
| 4 | Sanity | wrong column, empty filter (case mismatch), all-NaN, a mean outside [min, max], counts > rows | free |
| 5 | Cross-check | logic errors: wrong filter, wrong aggregation, NaN handling | 1 LLM call + 1 sandbox run |
| 6 | Grounding | hallucinated numbers in the prose | 1+ fast LLM calls |

**Cross-check details.** The second solution is prompted to use a *different* approach, so a
shared bug in one idiom is less likely to repeat. Comparison ignores column names, row order and
container type (dict vs DataFrame). It compares sorted numeric values within tolerance plus label
multisets, and accepts a ×100 percentage scale for single values. On a mismatch, **both** sides
are re-prompted, the primary with the other result and the cross-check with the primary's
result, so neither is assumed to be the oracle. If the independent solution cannot be made to run
at all, the run ends as `could_not_verify`: there is nothing to verify against.

**Grounding details.** Numbers are pulled out of the answer and matched against every number in
the result. Numbers inside result strings (e.g. dates), numbers in the question, and simple counts
(rows in the result, rows and columns in the data) also count. Rounding to the written precision
is allowed, as is `x%` for `x/100`. A wording failure is a narration problem, not a code problem,
so it does not trigger a code repair. The Narrator re-words up to `grounding_retries` times, then
falls back to a deterministic template that is grounded by construction. That fallback is
recorded in the check message.

**Known blind spot.** Both solutions come from the same model and the same plan. If the
*plan* misreads the question, both can agree and still be wrong. The Planner's explicit `intent`
sentence is shown in the trace so a human can catch this.

## Sandbox threat model

**Goal:** stop accidental damage and casual misuse by LLM-written code: reading `.env`, deleting
files, network calls, runaway loops, memory blow-ups, and output floods.

**Non-goal:** resisting a determined attacker who controls the generated code. CPython has no
supported in-process sandbox, so introspection tricks may defeat a blocklist.

Layers, each assuming the previous one failed:

1. **AST (`ast_checks.py`):** import allowlist with risky submodules blocked; no `eval`, `exec`,
   `compile`, `open`, `__import__`, `globals`, `vars`, `setattr` or `delattr`; no dunder names,
   attributes or dunder-looking strings; `getattr` only with a literal public name; no pandas,
   numpy or matplotlib file IO (`read_*`, `to_*`, `np.load`, `savefig`); no class definitions.
2. **Process:** `python -I` (ignores `PYTHON*` env vars and the user site), a scrubbed environment
   (no secrets), a temporary cwd, and stdin closed.
3. **Child runtime (`runner.py`):** restricted `__builtins__`, an import hook enforcing the
   allowlist again, `getattr`/`hasattr` refusing private names, and stdout/stderr into a capped
   buffer.
4. **Limits:** wall-clock timeout (kills the process), DataFrame result row cap, and
   `RLIMIT_AS` memory cap where `resource` exists (Linux; not Windows).

`runner.py` imports nothing from `datapilot`, so the child never loads config, the API key, or
LLM clients. The data reaches the child as a pickle written by the host, and results come back
as JSON.

**Stronger option:** run the same `Executor` interface inside Docker (`--network none`,
read-only root, non-root user, seccomp) or a gVisor/Firecracker microVM.

## LLM layer

```
LLMClient.complete(messages, role, budget, json_mode)
  for provider in (primary, fallback):
      cache hit?            → return (counted as cache_hit, not against the budget)
      budget.charge()       → BudgetExceededError past llm.budget.max_calls_per_run
      for attempt in retries:
          RateLimiter.wait()            (even spacing under requests_per_minute)
          provider.complete()
          on 429/5xx/timeout → sleep(uniform(c/2, c)), c = min(max, base·2^attempt),
                               never below retry-after
      on exhaustion → next provider
  → LLMUnavailableError with an actionable hint
```

- **Providers** do one request and map SDK errors to `RetryableLLMError` (429, 5xx, timeouts) or
  `LLMError` (bad key, unknown model, bad request). The Groq SDK's own retries are disabled so
  backoff happens in exactly one place.
- **Structured output** (`StructuredLLM`) asks for JSON mode, extracts the JSON (tolerating fences
  and prose), and validates it with Pydantic. On failure it appends the model's reply and the
  validation error to the conversation and asks again, up to `llm.max_parse_retries` times.
- **Cache:** SQLite, keyed on SHA-256 of (provider, model, messages, json_mode, temperature,
  max_tokens). With `temperature: 0`, benchmark reruns are nearly free.

## Data profile

Per column: dtype, a kind (numeric, categorical, datetime, boolean or text), null and unique
counts, numeric min/max/mean, datetime min/max, and top-5 values for categoricals. Numeric
columns with 10 or fewer distinct values (like `pclass`) also get top values. The profile adds N
sample rows (0 = schema only), truncates long strings, and is capped at 60 columns. It is
rendered to the LLM as compact text rather than JSON to save tokens, which matters under Groq's
tokens-per-minute limits.

## Storage

SQLite with three tables: `sessions` (file name, pickled data path, profile), `runs` (question,
status, verdict, plan, LLM calls, latency, full trace JSON) and `attempts` (one row per code
attempt: code, feedback, ok/blocked/timed-out, stdout/stderr, error, checks). The full
`RunTrace` JSON is stored for exact replay in the UI. The `attempts` table makes ad-hoc analysis
possible, e.g. `SELECT error, COUNT(*) FROM attempts WHERE ok = 0 GROUP BY 1`.

## Changes to the original brief

| Brief | Change | Why |
|---|---|---|
| Answer wording is part of verification | Grounding failures re-word, then use a template; they do not trigger a code repair | The code was already verified; only the prose was wrong. Repairing code for a wording problem wastes calls and can make things worse. |
| Cross-check mismatch triggers a repair | The independent solution is also re-generated on a mismatch | Otherwise a wrong cross-check would force a correct primary to "repair" into a wrong answer. |
| `could_not_verify` after 3 failed repairs | Also when the independent solution never runs | Without a second solution, check 5 cannot be satisfied. Claiming verification would be dishonest. |
| Sandbox memory default | 2048 MB | pandas + matplotlib already reserve several hundred MB of address space. A tight `RLIMIT_AS` breaks imports. |
| Folder list names agents planner, analyst, verifier | A small `narrator.py` is added | Keeps answer wording (an LLM call) out of the deterministic verifier module. |
