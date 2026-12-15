"""Full pipeline with a scripted fake LLM and the real sandbox, storage and API."""

import json

import pytest
from fastapi.testclient import TestClient

from datapilot.api import create_app
from datapilot.schemas import AttemptRole, CheckName, RunStatus, VerdictStatus


def plan_json(kind="number", columns=("value",), **extra):
    payload = {
        "intent": "Compute it",
        "columns_needed": list(columns),
        "steps": ["do the thing"],
        "expected_answer_type": kind,
        "is_ambiguous": False,
        "clarifying_question": None,
        "answerable": True,
        "unanswerable_reason": None,
    }
    payload.update(extra)
    return json.dumps(payload)


def code(text):
    return f"```python\n{text}\n```"


MEAN = code("result = float(df['value'].mean())")
MEAN_ALT = code("result = float(df['value'].sum() / df['value'].count())")


def test_success_on_first_attempt(session):
    services, llm, record = session(
        {
            "planner": [plan_json()],
            "analyst": [MEAN],
            "cross": [MEAN_ALT],
            "narrator": ["The average value is 3.0."],
        }
    )
    response = services.orchestrator.ask(record, "What is the average value?")
    assert response.status is RunStatus.ANSWERED
    assert response.verdict.status is VerdictStatus.VERIFIED
    assert response.verdict.attempts_used == 1
    assert response.answer == "The average value is 3.0."
    assert response.result == 3.0
    assert [c.name for c in response.verdict.checks] == list(CheckName)
    assert response.trace.llm_calls == 4

    stored = services.storage.get_run(record.id, response.run_id)
    assert stored.status is RunStatus.ANSWERED
    assert services.storage.count_attempts(response.run_id) == 2  # primary + cross-check


def test_repair_after_real_traceback_and_regrounding(session):
    services, llm, record = session(
        {
            "planner": [plan_json()],
            "analyst": [code("result = float(df['Value'].mean())"), MEAN],
            "cross": [MEAN_ALT],
            "narrator": ["The average value is 42.", "The average value is 3.0."],
        }
    )
    response = services.orchestrator.ask(record, "What is the average value?")
    assert response.status is RunStatus.ANSWERED
    assert response.verdict.status is VerdictStatus.REPAIRED
    assert response.verdict.attempts_used == 2
    primaries = response.trace.primary_attempts()
    assert not primaries[0].passed
    assert primaries[0].first_failure().name is CheckName.EXECUTION
    assert "KeyError" in primaries[1].feedback  # the real traceback was fed back
    repair_prompt = [m for agent, m in llm.calls if agent == "analyst"][1][-1]["content"]
    assert "KeyError" in repair_prompt and "df['Value']" in repair_prompt
    grounding = response.verdict.checks[-1]
    assert grounding.name is CheckName.GROUNDING and "re-wording" in grounding.message


def test_cross_check_mismatch_triggers_repair(session):
    services, llm, record = session(
        {
            "planner": [plan_json()],
            "analyst": [code("result = float(df['value'].max())"), MEAN],
            "cross": [MEAN_ALT, MEAN_ALT],
            "narrator": ["The average value is 3.0."],
        }
    )
    response = services.orchestrator.ask(record, "What is the average value?")
    assert response.verdict.status is VerdictStatus.REPAIRED
    first = response.trace.primary_attempts()[0]
    cross = first.checks[-1]
    assert cross.name is CheckName.CROSS_CHECK and not cross.passed
    assert "5" in cross.message and "3" in cross.message
    assert "cross_check" in response.trace.primary_attempts()[1].feedback
    # both sides were challenged: a fresh independent solution was written
    assert llm.count("cross") == 2
    roles = [a.role for a in response.trace.attempts]
    assert roles.count(AttemptRole.CROSS_CHECK) == 2


def test_could_not_verify_after_max_attempts(session, settings):
    services, llm, record = session(
        {
            "planner": [plan_json()],
            "analyst": [code("result = df['missing'].sum()")],
            "cross": [MEAN_ALT],
            "narrator": ["unused"],
        }
    )
    response = services.orchestrator.ask(record, "What is the average value?")
    max_attempts = 1 + settings.verifier.max_repair_attempts
    assert response.status is RunStatus.COULD_NOT_VERIFY
    assert response.verdict.status is VerdictStatus.COULD_NOT_VERIFY
    assert response.verdict.attempts_used == max_attempts
    assert response.answer is None and response.result is None
    assert "KeyError" in response.message
    assert llm.count("analyst") == max_attempts
    assert llm.count("narrator") == 0  # never words an unverified answer


def test_clarifying_question_and_unanswerable(session):
    services, _, record = session(
        {
            "planner": [
                plan_json(is_ambiguous=True, clarifying_question="Best by which measure?"),
                plan_json(answerable=False, unanswerable_reason="There is no name column."),
            ]
        }
    )
    clarify = services.orchestrator.ask(record, "Which group is best?")
    assert clarify.status is RunStatus.NEEDS_CLARIFICATION
    assert clarify.clarifying_question == "Best by which measure?"
    assert not clarify.trace.attempts
    unanswerable = services.orchestrator.ask(record, "What is the name of row 1?")
    assert unanswerable.status is RunStatus.UNANSWERABLE
    assert "name column" in unanswerable.message


def test_unsafe_code_is_blocked_then_repaired(session):
    services, _, record = session(
        {
            "planner": [plan_json()],
            "analyst": [code("import os\nresult = 1"), MEAN],
            "cross": [MEAN_ALT],
            "narrator": ["The average value is 3.0."],
        }
    )
    response = services.orchestrator.ask(record, "What is the average value?")
    first = response.trace.primary_attempts()[0]
    assert first.execution.blocked
    assert first.first_failure().name is CheckName.STATIC
    assert response.verdict.status is VerdictStatus.REPAIRED


def test_llm_failure_becomes_error_response(session):
    services, _, record = session({"planner": ["not json"] * 5})
    response = services.orchestrator.ask(record, "What is the average value?")
    assert response.status is RunStatus.ERROR
    assert "Plan" in response.message


def test_planner_analyst_mode_skips_verification(session):
    services, llm, record = session(
        {
            "planner": [plan_json()],
            "analyst": [code("result = float(df['value'].max())")],
            "narrator": ["The value is 5.0."],
        }
    )
    response = services.orchestrator.ask(
        record, "What is the average value?", mode="planner_analyst"
    )
    assert response.status is RunStatus.ANSWERED
    assert response.verdict is None and response.result == 5.0
    assert llm.count("cross") == 0


# --- API ----------------------------------------------------------------------------------------


@pytest.fixture
def client_for(make_services):
    def _make(scripts):
        services, llm = make_services(scripts)
        return TestClient(create_app(services=services)), llm

    return _make


def test_api_end_to_end_with_chart(client_for, csv_bytes):
    chart_code = code(
        "data = df.groupby('group', as_index=False)['value'].sum()\n"
        "fig, ax = plt.subplots()\nax.bar(data['group'], data['value'])\n"
        "save_chart(fig)\nresult = data"
    )
    client, _ = client_for(
        {
            "planner": [plan_json(kind="chart", columns=("group", "value"))],
            "analyst": [chart_code],
            "cross": [
                code("result = df.pivot_table(index='group', values='value', aggfunc='sum')")
            ],
            "narrator": ["Group b has the larger total, 12.0, versus 3.0 for group a."],
        }
    )
    assert client.get("/api/health").json()["status"] == "ok"

    upload = client.post("/api/sessions", files={"file": ("small.csv", csv_bytes, "text/csv")})
    assert upload.status_code == 200, upload.text
    session = upload.json()
    assert session["n_rows"] == 5 and session["profile"]["columns"][0]["name"] == "group"

    asked = client.post(
        f"/api/sessions/{session['session_id']}/ask", json={"question": "Plot total value by group"}
    )
    assert asked.status_code == 200, asked.text
    body = asked.json()
    assert body["status"] == "answered", body.get("message")
    assert body["verdict"]["status"] == "verified"
    assert len(body["chart_urls"]) == 1

    png = client.get(body["chart_urls"][0])
    assert png.status_code == 200 and png.headers["content-type"] == "image/png"

    run = client.get(f"/api/sessions/{session['session_id']}/runs/{body['run_id']}")
    assert run.status_code == 200 and run.json()["run_id"] == body["run_id"]

    assert client.get("/").status_code == 200  # the web UI is served


def test_api_rejects_bad_input(client_for):
    client, _ = client_for({"planner": [plan_json()]})
    bad_type = client.post("/api/sessions", files={"file": ("x.txt", b"hello", "text/plain")})
    assert bad_type.status_code == 400 and "Unsupported" in bad_type.json()["detail"]
    garbage = client.post(
        "/api/sessions", files={"file": ("x.xlsx", b"garbage", "application/octet-stream")}
    )
    assert garbage.status_code == 400
    missing = client.post("/api/sessions/" + "0" * 32 + "/ask", json={"question": "hi"})
    assert missing.status_code == 404
    assert client.get("/charts/../../secret.png").status_code == 404
    assert client.get("/api/sessions/nothex/runs/" + "0" * 32).status_code == 404
