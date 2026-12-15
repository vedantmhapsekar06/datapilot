"""Load config.yaml and .env into one validated, immutable Settings object.

Non-secret settings come from config.yaml. Secrets come only from the environment (.env).
Unknown keys are rejected so a typo in config.yaml fails loudly instead of being ignored.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from datapilot import DataPilotError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ENV_VAR = "DATAPILOT_CONFIG"
SECRET_ENV_VARS = ("GROQ_API_KEY",)

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


class ConfigError(DataPilotError):
    """config.yaml is missing, malformed, or holds an invalid value."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AppConfig(_Section):
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class ModelsConfig(_Section):
    reasoning: str = Field(min_length=1)
    fast: str = Field(min_length=1)


class RateLimitConfig(_Section):
    requests_per_minute: int = Field(gt=0)
    max_retries: int = Field(ge=0)
    backoff_base_s: float = Field(gt=0)
    backoff_max_s: float = Field(gt=0)


class BudgetConfig(_Section):
    max_calls_per_run: int = Field(gt=0)


class CacheConfig(_Section):
    enabled: bool = True
    path: Path


class LLMConfig(_Section):
    primary: Literal["groq", "ollama"]
    fallback: Literal["ollama", "none"]
    temperature: float = Field(ge=0.0, le=2.0)
    max_tokens: int = Field(gt=0)
    request_timeout_s: float = Field(gt=0)
    max_parse_retries: int = Field(ge=0)
    rate_limit: RateLimitConfig
    budget: BudgetConfig
    cache: CacheConfig


class OllamaConfig(_Section):
    enabled: bool = False
    base_url: str
    models: ModelsConfig


class DataConfig(_Section):
    max_upload_mb: int = Field(gt=0)
    max_rows: int = Field(gt=0)
    allowed_extensions: tuple[str, ...]


class ProfileConfig(_Section):
    sample_rows: int = Field(ge=0, description="0 = schema only")
    max_columns: int = Field(gt=0)
    top_values: int = Field(ge=0)
    max_value_chars: int = Field(gt=0)


class SandboxConfig(_Section):
    timeout_s: float = Field(gt=0)
    max_output_bytes: int = Field(gt=0)
    memory_limit_mb: int = Field(gt=0)
    max_result_rows: int = Field(gt=0)
    allowed_imports: tuple[str, ...]
    chart_dpi: int = Field(gt=0)


class VerifierConfig(_Section):
    max_repair_attempts: int = Field(ge=0)
    cross_check: bool = True
    cross_check_retries: int = Field(ge=0)
    rel_tol: float = Field(ge=0)
    abs_tol: float = Field(ge=0)
    grounding_rel_tol: float = Field(ge=0)
    grounding_retries: int = Field(ge=0)


class StorageConfig(_Section):
    db_path: Path
    artifacts_dir: Path


class ApiConfig(_Section):
    host: str
    port: int = Field(gt=0, lt=65536)
    web_dir: Path
    max_question_chars: int = Field(gt=0)


class BenchmarkConfig(_Section):
    questions_path: Path
    results_dir: Path
    data_dir: Path
    datasets: dict[str, str]


class Settings(_Section):
    app: AppConfig
    models: ModelsConfig
    llm: LLMConfig
    ollama: OllamaConfig
    data: DataConfig
    profile: ProfileConfig
    sandbox: SandboxConfig
    verifier: VerifierConfig
    storage: StorageConfig
    api: ApiConfig
    benchmark: BenchmarkConfig

    # Filled by load_settings, never read from config.yaml.
    base_dir: Path = Field(default=PROJECT_ROOT, exclude=True)
    groq_api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)

    def resolve(self, path: Path) -> Path:
        """Resolve a configured path relative to the directory holding config.yaml."""
        return path if path.is_absolute() else (self.base_dir / path).resolve()


def load_settings(config_path: Path | None = None, env_file: Path | None = None) -> Settings:
    """Read .env (without overriding real env vars) and config.yaml, then validate both."""
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)

    path = Path(config_path or os.environ.get(CONFIG_ENV_VAR) or PROJECT_ROOT / "config.yaml")
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")

    leaked = {"base_dir", "groq_api_key"} & raw.keys()
    if leaked:
        raise ConfigError(f"{sorted(leaked)} cannot be set in {path.name}; secrets go in .env")

    try:
        return Settings(
            **raw,
            base_dir=path.resolve().parent,
            groq_api_key=os.environ.get("GROQ_API_KEY") or None,
        )
    except ValidationError as exc:
        raise ConfigError(f"Invalid settings in {path}:\n{exc}") from exc


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, loaded once."""
    return load_settings()


def setup_logging(level: str | None = None) -> None:
    """Configure root logging once. Never log secrets or raw data rows."""
    logging.basicConfig(level=level or get_settings().app.log_level, format=LOG_FORMAT)
