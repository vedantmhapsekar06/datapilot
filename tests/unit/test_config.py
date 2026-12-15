from pathlib import Path

import pytest
import yaml

from datapilot.config import PROJECT_ROOT, ConfigError, load_settings

REPO_CONFIG = PROJECT_ROOT / "config.yaml"


def _write_config(tmp_path: Path, mutate=None) -> Path:
    raw = yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))
    if mutate:
        mutate(raw)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.fixture
def no_env(tmp_path, monkeypatch):
    """Isolate tests from the developer's real .env and environment."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("DATAPILOT_CONFIG", raising=False)
    return tmp_path / "missing.env"


def test_repo_config_loads(no_env):
    settings = load_settings(REPO_CONFIG, env_file=no_env)
    assert settings.models.reasoning
    assert settings.models.fast
    assert settings.verifier.max_repair_attempts == 3
    assert settings.verifier.cross_check is True
    assert settings.profile.max_columns == 60
    assert settings.profile.sample_rows == 5
    assert settings.groq_api_key is None


def test_unknown_key_is_rejected(tmp_path, no_env):
    path = _write_config(tmp_path, lambda r: r["verifier"].update(max_repair_attempt=3))
    with pytest.raises(ConfigError, match="max_repair_attempt"):
        load_settings(path, env_file=no_env)


def test_invalid_value_is_rejected(tmp_path, no_env):
    path = _write_config(tmp_path, lambda r: r["profile"].update(sample_rows=-1))
    with pytest.raises(ConfigError):
        load_settings(path, env_file=no_env)


def test_secret_in_yaml_is_rejected(tmp_path, no_env):
    path = _write_config(tmp_path, lambda r: r.update(groq_api_key="gsk_fake"))
    with pytest.raises(ConfigError, match="secrets go in .env"):
        load_settings(path, env_file=no_env)


def test_api_key_comes_from_env_and_is_hidden(monkeypatch, no_env):
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    settings = load_settings(REPO_CONFIG, env_file=no_env)
    assert settings.groq_api_key.get_secret_value() == "test-key-not-real"
    assert "test-key-not-real" not in repr(settings)
    assert "groq_api_key" not in settings.model_dump()


def test_config_path_from_env_var(tmp_path, monkeypatch, no_env):
    path = _write_config(tmp_path, lambda r: r["api"].update(port=9123))
    monkeypatch.setenv("DATAPILOT_CONFIG", str(path))
    assert load_settings(env_file=no_env).api.port == 9123


def test_relative_paths_resolve_against_config_dir(tmp_path, no_env):
    settings = load_settings(_write_config(tmp_path), env_file=no_env)
    assert settings.resolve(settings.storage.db_path).is_relative_to(tmp_path.resolve())


def test_missing_config_file(tmp_path, no_env):
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "nope.yaml", env_file=no_env)


def test_env_example_has_no_values():
    for line in (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            assert value == "", f"{key} in .env.example must be an empty placeholder"
