# DataPilot

Upload a spreadsheet, ask a question in plain English, and get a chart and an answer backed by
code that actually ran and was verified against the data.

> **Status:** Phase 1 (foundation). The pipeline is not built yet. See [brain.md](brain.md) for
> the full design and progress.

## How it will work

1. **Profile**: DataPilot builds a compact profile of your file (column types, null counts,
   ranges, top values, a few sample rows).
2. **Plan**: an LLM planner turns your question into a plan, or asks one clarifying question if
   the question is ambiguous.
3. **Code**: an analyst agent writes pandas code against the profile.
4. **Run**: the code runs in a sandboxed subprocess.
5. **Verify**: six checks (static safety, clean execution, answer type, data sanity, an
   independent second solution, and numeric grounding of the final sentence). Failures are fed
   back for up to 3 repair attempts. If it still fails, DataPilot says **could not verify**
   rather than guessing.

## Privacy

Only the data profile is sent to the LLM, never the full file. Set `profile.sample_rows: 0` in
`config.yaml` to send the schema and summary statistics only.

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env   # then put your Groq key in .env
pytest
```

## Limitations

- The sandbox is layered defence (AST blocklist, restricted builtins, scrubbed env, timeout,
  output cap, memory limit where the OS allows it). **It is not a hard security boundary.** Do not
  run it as a public service on untrusted input without a container or VM around it.
- Groq's free tier is small (about 10 requests/minute and 100 requests/day per model at the time
  of writing). DataPilot throttles, backs off, caches responses, and caps calls per question, but a
  heavy session can still hit the daily limit.

## License

MIT
