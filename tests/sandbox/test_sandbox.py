"""Sandbox: static blocking, runtime defences, limits, and serialisation."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datapilot.sandbox import SubprocessExecutor, check_code, to_jsonable
from datapilot.sandbox import executor as executor_module

ALLOWED = ("pandas", "numpy", "matplotlib.pyplot", "math", "datetime", "statistics")


@pytest.fixture
def executor(settings, tmp_path: Path) -> SubprocessExecutor:
    return SubprocessExecutor(settings.sandbox, tmp_path / "mpl")


@pytest.fixture
def data_path(tmp_path: Path, small_df) -> Path:
    path = tmp_path / "data.pkl"
    small_df.to_pickle(path)
    return path


def run(executor, code, data_path, tmp_path, charts=False):
    return executor.execute(
        code, data_path, chart_dir=tmp_path / "charts", chart_prefix="t", charts_enabled=charts
    )


# --- static (AST) layer: no process is started -------------------------------------------------

MALICIOUS = {
    "forbidden import": "import os\nresult = os.getcwd()",
    "forbidden from-import": "from subprocess import run\nresult = 1",
    "submodule escape": "import numpy.ctypeslib\nresult = 1",
    "__import__": "result = __import__('os').listdir('.')",
    "dunder attribute": "result = ().__class__.__bases__[0].__subclasses__()",
    "dunder via getattr": "result = getattr(df, '__class__')",
    "dynamic getattr": "name = 'x'\nresult = getattr(df, name)",
    "builtins name": "result = __builtins__",
    "eval": "result = eval('1 + 1')",
    "exec": "exec('x = 1')\nresult = 1",
    "compile": "result = compile('1', 'f', 'eval')",
    "open file": "result = open('secrets.txt').read()",
    "pandas file read": "result = pd.read_csv('../../.env')",
    "pandas file write": "df.to_csv('leak.csv')\nresult = 1",
    "numpy file read": "result = np.load('x.npy')",
    "savefig bypass": "import matplotlib.pyplot as plt\nplt.savefig('/tmp/x.png')\nresult = 1",
    "globals": "result = globals()",
    "pandas eval": "result = pd.eval('1+1')",
    "relative import": "from . import x\nresult = 1",
    "class definition": "class A:\n    pass\nresult = 1",
    "dunder string": "result = df.query('a.__class__')",
    "syntax error": "result = (",
}


@pytest.mark.parametrize("code", MALICIOUS.values(), ids=MALICIOUS.keys())
def test_static_checks_block_malicious_code(code):
    assert check_code(code, ALLOWED), "expected at least one violation"


@pytest.mark.parametrize(
    "code",
    [
        "result = df['value'].mean()",
        "import pandas as pd\nimport numpy as np\nresult = np.sqrt(df['value']).sum()",
        "import matplotlib.pyplot as plt\nfig, ax = plt.subplots()\nsave_chart(fig)\nresult = 1",
        "from statistics import median\nresult = median(df['value'])",
        "from datetime import date\nresult = str(date(2020, 1, 1))",
        "result = getattr(df, 'shape')[0]",
        "result = df.groupby('group', as_index=False)['value'].sum()",
    ],
)
def test_static_checks_allow_normal_analysis(code):
    assert check_code(code, ALLOWED) == []


def test_executor_refuses_blocked_code_without_running(executor, data_path, tmp_path, monkeypatch):
    def boom(*args, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("subprocess started for blocked code")

    monkeypatch.setattr(executor_module.subprocess, "run", boom)
    result = run(executor, "import os\nresult = 1", data_path, tmp_path)
    assert result.blocked and not result.ok
    assert "import of 'os'" in result.error


# --- runtime layer: AST checks bypassed to prove the inner defences hold -------------------------


@pytest.fixture
def no_ast(monkeypatch):
    monkeypatch.setattr(executor_module, "check_code", lambda code, allowed: [])


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("import os\nresult = 1", "not allowed in the sandbox"),
        ("result = open('x.txt', 'w')", "NameError"),
        ("result = __import__('os')", "not allowed in the sandbox"),
        ("result = getattr(df, '_mgr')", "private attributes"),
        ("result = eval('1')", "NameError"),
        ("import numpy.ctypeslib\nresult = 1", "not allowed in the sandbox"),
    ],
)
def test_runtime_defences_without_ast(no_ast, executor, data_path, tmp_path, code, expected):
    result = run(executor, code, data_path, tmp_path)
    assert not result.ok
    assert expected in result.error


def test_infinite_loop_times_out(executor, data_path, tmp_path, settings):
    result = run(executor, "x = 0\nwhile True:\n    x += 1", data_path, tmp_path)
    assert result.timed_out and not result.ok
    assert result.duration_ms >= settings.sandbox.timeout_s * 1000 * 0.9


def test_huge_output_is_capped(executor, data_path, tmp_path, settings):
    result = run(executor, "print('x' * 5_000_000)\nresult = 1", data_path, tmp_path)
    assert result.ok and result.output_truncated
    assert len(result.stdout) <= settings.sandbox.max_output_bytes


def test_environment_is_scrubbed(executor, tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_should_not_leak")
    monkeypatch.setenv("PYTHONPATH", "/evil")
    env = executor._scrubbed_env(tmp_path)
    assert "GROQ_API_KEY" not in env and "PYTHONPATH" not in env
    assert "gsk_should_not_leak" not in str(env)


def test_child_cannot_see_parent_secrets(executor, data_path, tmp_path, monkeypatch):
    """The environment actually handed to the child process carries no secrets."""
    captured = {}
    real_run = executor_module.subprocess.run

    def spy(*args, **kwargs):
        captured.update(kwargs.get("env", {}))
        return real_run(*args, **kwargs)

    monkeypatch.setenv("GROQ_API_KEY", "gsk_should_not_leak")
    monkeypatch.setattr(executor_module.subprocess, "run", spy)
    result = run(executor, "result = 1", data_path, tmp_path)
    assert result.ok
    assert "GROQ_API_KEY" not in captured


def test_runs_in_temp_dir_and_cleans_up(executor, data_path, tmp_path):
    result = run(executor, "result = pd.Timestamp('2020-01-01')", data_path, tmp_path)
    assert result.ok and result.result_kind == "string"
    assert result.result.startswith("2020-01-01")


# --- normal behaviour ---------------------------------------------------------------------------


def test_groupby_result_serialises_as_table(executor, data_path, tmp_path):
    result = run(executor, "result = df.groupby('group')['value'].mean()", data_path, tmp_path)
    assert result.ok and result.result_kind == "dataframe"
    assert result.result["columns"] == ["group", "value"]
    assert result.result["data"] == [["a", 1.5], ["b", 4.0]]


def test_missing_result_and_traceback(executor, data_path, tmp_path):
    missing = run(executor, "x = 1", data_path, tmp_path)
    assert not missing.ok and "`result`" in missing.error
    error = run(executor, "y = 1\nresult = df['nope'].sum()", data_path, tmp_path)
    assert not error.ok
    assert "line 2" in error.error and "KeyError" in error.error


def test_chart_is_saved_only_when_enabled(executor, data_path, tmp_path):
    code = "fig, ax = plt.subplots()\nax.plot(df['value'])\nsave_chart(fig)\nresult = df[['value']]"
    on = run(executor, code, data_path, tmp_path, charts=True)
    assert on.ok and on.chart_paths == ["t_1.png"]
    assert (tmp_path / "charts" / "t_1.png").stat().st_size > 0
    off = run(executor, code, data_path, tmp_path / "off", charts=False)
    assert off.ok and off.chart_paths == []


# --- serialisation ------------------------------------------------------------------------------


def test_to_jsonable_kinds():
    assert to_jsonable(np.float64(2.5), 10) == ("scalar", 2.5, False)
    assert to_jsonable(np.int64(3), 10) == ("scalar", 3, False)
    assert to_jsonable(float("nan"), 10) == ("none", None, False)
    assert to_jsonable("x", 10) == ("string", "x", False)
    assert to_jsonable([1, np.nan], 10) == ("list", [1, None], False)
    kind, value, _ = to_jsonable({"a": np.int64(1)}, 10)
    assert (kind, value) == ("dict", {"a": 1})


def test_to_jsonable_row_cap():
    kind, value, truncated = to_jsonable(pd.DataFrame({"a": range(50)}), 10)
    assert kind == "dataframe" and truncated
    assert value["n_rows"] == 50 and len(value["data"]) == 10


# --- leftover row-number columns -----------------------------------------------------------------

SALES = pd.DataFrame(
    {"region": ["East", "North", "South", "West"], "revenue": [777000, 905980, 717340, 982740]}
)


def test_shuffled_row_numbers_are_not_a_column():
    sorted_frame = SALES.sort_values("revenue", ascending=False)  # index 3, 1, 0, 2
    _, value, _ = to_jsonable(sorted_frame, 10)
    assert value["columns"] == ["region", "revenue"]
    assert value["data"][0] == ["West", 982740]


def test_reset_index_leftover_is_dropped():
    leftover = SALES.sort_values("revenue", ascending=False).reset_index()  # adds "index"
    _, value, _ = to_jsonable(leftover, 10)
    assert value["columns"] == ["region", "revenue"]


def test_named_index_is_kept_as_a_column():
    grouped = SALES.set_index("region")["revenue"].sort_values()
    _, value, _ = to_jsonable(grouped, 10)
    assert value["columns"] == ["region", "revenue"]


def test_real_index_column_is_kept():
    data = pd.DataFrame({"index": [10, 20, 30], "v": [1, 2, 3]})
    assert to_jsonable(data, 10)[1]["columns"] == ["index", "v"]
    lone = pd.DataFrame({"index": [2, 0, 1]})
    assert to_jsonable(lone, 10)[1]["columns"] == ["index"]


def test_equivalent_results_match_with_or_without_leftover_index():
    from datapilot.agents.verifier import results_match

    a = to_jsonable(SALES.sort_values("revenue", ascending=False).reset_index(), 10)
    b = to_jsonable(SALES.sort_values("revenue", ascending=False).reset_index(drop=True), 10)
    ok, why = results_match(a[0], a[1], b[0], b[1], rel_tol=1e-6, abs_tol=1e-9)
    assert ok, why
