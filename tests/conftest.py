"""Shared fixtures. No test needs network access or an API key."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from datapilot.config import PROJECT_ROOT, CacheConfig, Settings, StorageConfig, load_settings
from datapilot.llm import LLMClient, LLMProvider, Message, ModelRole
from datapilot.pipeline import Services, build_services
from datapilot.sandbox import SubprocessExecutor
from datapilot.storage import SessionRecord


@pytest.fixture(autouse=True)
def _no_real_key(monkeypatch):
    """Make sure no test ever talks to Groq, even if the developer has a key set."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("DATAPILOT_CONFIG", raising=False)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Repo config with storage, cache and charts redirected into a temp folder."""
    base = load_settings(PROJECT_ROOT / "config.yaml", env_file=tmp_path / "missing.env")
    llm = base.llm.model_copy(
        update={
            "cache": CacheConfig(enabled=False, path=tmp_path / "cache.sqlite"),
            "rate_limit": base.llm.rate_limit.model_copy(
                update={
                    "requests_per_minute": 100000,
                    "backoff_base_s": 0.001,
                    "backoff_max_s": 0.002,
                }
            ),
        }
    )
    sandbox = base.sandbox.model_copy(update={"timeout_s": 8.0})
    return base.model_copy(
        update={
            "llm": llm,
            "sandbox": sandbox,
            "storage": StorageConfig(
                db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "art"
            ),
        }
    )


class ScriptedProvider(LLMProvider):
    """A fake LLM that replies from per-agent scripts, detected from the system prompt.

    Scripts are lists; each call pops the next reply, and the last reply repeats.
    """

    name = "fake"

    def __init__(self, scripts: dict[str, list[str]]) -> None:
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.calls: list[tuple[str, list[Message]]] = []

    def model_for(self, role: ModelRole) -> str:
        return f"fake-{role}"

    @staticmethod
    def agent_of(messages: list[Message]) -> str:
        system = messages[0]["content"]
        if "You are the Planner" in system:
            return "planner"
        if "INDEPENDENT CROSS-CHECK MODE" in system:
            return "cross"
        if "You are the Analyst" in system:
            return "analyst"
        if "You are the Narrator" in system:
            return "narrator"
        return "single_shot"

    def complete(self, *, model, messages, json_mode, temperature, max_tokens) -> str:
        agent = self.agent_of(messages)
        self.calls.append((agent, messages))
        script = self.scripts.get(agent)
        if not script:
            raise AssertionError(f"No scripted reply for agent '{agent}'")
        return script.pop(0) if len(script) > 1 else script[0]

    def count(self, agent: str) -> int:
        return sum(1 for a, _ in self.calls if a == agent)


@pytest.fixture
def make_services(
    settings: Settings,
) -> Callable[[dict[str, list[str]]], tuple[Services, ScriptedProvider]]:
    """Factory: build real services (sandbox, storage) around a scripted fake LLM."""

    def _make(scripts: dict[str, list[str]]) -> tuple[Services, ScriptedProvider]:
        provider = ScriptedProvider(scripts)
        client = LLMClient(settings.llm, provider, sleep=lambda _: None)
        executor = SubprocessExecutor(
            settings.sandbox, settings.resolve(settings.storage.artifacts_dir) / "mplconfig"
        )
        return build_services(settings, llm=client, executor=executor), provider

    return _make


@pytest.fixture
def small_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "group": ["a", "a", "b", "b", "b"],
            "value": [1.0, 2.0, 3.0, 4.0, 5.0],
            "flag": [True, False, True, True, False],
        }
    )


@pytest.fixture
def csv_bytes(small_df: pd.DataFrame) -> bytes:
    return small_df.to_csv(index=False).encode("utf-8")


@pytest.fixture
def session(
    make_services, csv_bytes
) -> Callable[[dict[str, list[str]]], tuple[Services, ScriptedProvider, SessionRecord]]:
    """Factory: services + fake LLM + a session holding `small_df`."""
    from datapilot.pipeline import create_session

    def _make(scripts: dict[str, list[str]]):
        services, provider = make_services(scripts)
        record = create_session(services, "small.csv", csv_bytes)
        return services, provider, record

    return _make
