"""Sandbox child process and result serialisation.

Run as a script by SubprocessExecutor:  python -I runner.py <job.json>

This module is deliberately standalone: it imports nothing from `datapilot`, so the child process
does not load the app (config, secrets, LLM clients). The host also imports `to_jsonable` and
`json_scalar` from here so serialisation is defined in exactly one place.
"""

from __future__ import annotations

import builtins
import datetime as _dt
import io
import json
import math
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

SAFE_BUILTINS = (
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "frozenset",
    "hash",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "pow",
    "print",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "chr",
    "ord",
    "callable",
    "ArithmeticError",
    "AssertionError",
    "AttributeError",
    "Exception",
    "IndexError",
    "KeyError",
    "LookupError",
    "NameError",
    "NotImplementedError",
    "OverflowError",
    "RuntimeError",
    "StopIteration",
    "TypeError",
    "ValueError",
    "ZeroDivisionError",
)


# --- Serialisation (shared with the host) -------------------------------------------------------


def json_scalar(value: Any) -> Any:
    """Convert one pandas/numpy/python scalar to a JSON-safe value (NaN/NaT -> None)."""
    import numpy as np
    import pandas as pd

    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        f = float(value)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(value, str):
        return value
    if isinstance(value, pd.Timestamp | _dt.datetime | _dt.date | _dt.time):
        return value.isoformat()
    if isinstance(value, pd.Timedelta | _dt.timedelta | pd.Period | pd.Interval):
        return str(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _frame_to_json(df: Any, max_rows: int) -> dict[str, Any]:
    import pandas as pd

    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [" / ".join(str(p) for p in col if str(p)) for col in df.columns]
    # An unnamed integer index is pandas' row numbering (possibly shuffled by sort_values or
    # thinned by a filter), not data: drop it instead of turning it into an "index" column.
    row_numbers = df.index.name is None and pd.api.types.is_integer_dtype(df.index.dtype)
    df = df.reset_index(drop=row_numbers)
    df = _drop_leftover_index(df)
    columns = [str(c) for c in df.columns]
    head = df.head(max_rows)
    data = [[json_scalar(v) for v in row] for row in head.itertuples(index=False, name=None)]
    return {"columns": columns, "data": data, "n_rows": int(len(df))}


LEFTOVER_INDEX_NAMES = ("index", "level_0")


def _drop_leftover_index(df: Any) -> Any:
    """Drop columns left behind by a bare `reset_index()`: named "index"/"level_0" and holding
    exactly the row numbers 0..n-1 in some order. They carry no data, and keeping them makes two
    equivalent results look different to the cross-check."""
    import pandas as pd

    n = len(df)
    for name in LEFTOVER_INDEX_NAMES:
        if name not in df.columns or df.shape[1] < 2 or n == 0:
            continue
        col = df[name]
        if isinstance(col, pd.DataFrame) or not pd.api.types.is_integer_dtype(col.dtype):
            continue
        if sorted(col.tolist()) == list(range(n)):
            df = df.drop(columns=name)
    return df


def _to_json_value(value: Any, max_rows: int, depth: int = 0) -> Any:
    import numpy as np
    import pandas as pd

    if depth > 6:
        return str(value)
    if isinstance(value, pd.DataFrame):
        return _frame_to_json(value, max_rows)
    if isinstance(value, pd.Series):
        return _frame_to_json(_series_frame(value), max_rows)
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, dict):
        return {str(k): _to_json_value(v, max_rows, depth + 1) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset | pd.Index):
        items = list(value)[:max_rows]
        return [_to_json_value(v, max_rows, depth + 1) for v in items]
    return json_scalar(value)


def _series_frame(series: Any) -> Any:
    import pandas as pd

    name = series.name if series.name is not None else "value"
    frame = series.to_frame(name=str(name))
    row_numbers = series.index.name is None and pd.api.types.is_integer_dtype(series.index.dtype)
    return frame.reset_index(drop=row_numbers)


def to_jsonable(value: Any, max_rows: int) -> tuple[str, Any, bool]:
    """Serialise an analysis `result`. Returns (kind, json_value, truncated).

    kind is one of: scalar, string, list, dict, dataframe, none. Series become DataFrames.
    """
    import numpy as np
    import pandas as pd

    if isinstance(value, pd.DataFrame | pd.Series):
        frame = value if isinstance(value, pd.DataFrame) else _series_frame(value)
        payload = _frame_to_json(frame, max_rows)
        return "dataframe", payload, payload["n_rows"] > max_rows
    if value is None:
        return "none", None, False
    if isinstance(value, str):
        return "string", value, False
    if isinstance(value, dict):
        return "dict", _to_json_value(value, max_rows), False
    if isinstance(value, list | tuple | set | frozenset | np.ndarray | pd.Index):
        length = len(value)
        return "list", _to_json_value(value, max_rows), length > max_rows
    scalar = json_scalar(value)
    if isinstance(scalar, str) and not isinstance(value, str):
        # dates, timedeltas, periods: report as strings
        return "string", scalar, False
    return ("none" if scalar is None else "scalar"), scalar, False


# --- Child process ------------------------------------------------------------------------------


class _CappedWriter(io.TextIOBase):
    """A text sink that keeps only the first `cap` characters."""

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.parts: list[str] = []
        self.size = 0
        self.truncated = False

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        room = self.cap - self.size
        if room <= 0:
            self.truncated = True
            return len(s)
        piece = s[:room]
        self.parts.append(piece)
        self.size += len(piece)
        if len(s) > room:
            self.truncated = True
        return len(s)

    def getvalue(self) -> str:
        return "".join(self.parts)


_FORBIDDEN_MODULE_PARTS = {"ctypeslib", "f2py", "distutils", "testing", "io", "_core"}


def _module_allowed(name: str, allowed: list[str]) -> bool:
    if any(part in _FORBIDDEN_MODULE_PARTS for part in name.split(".")):
        return False
    return any(name == a or name.startswith(a + ".") for a in allowed)


def _limit_memory(megabytes: int) -> bool:
    """Cap the address space via `resource` (POSIX only). Returns True if applied."""
    try:
        import resource
    except ImportError:  # Windows
        return False
    limit = megabytes * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ValueError, OSError):
        return False
    return True


def _format_error(exc: BaseException, code: str) -> str:
    """Traceback focused on the user's code: its line numbers plus the final exception."""
    lines = code.splitlines()
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == "<analysis>"]
    out = []
    for frame in frames:
        text = (
            lines[frame.lineno - 1].strip() if frame.lineno and frame.lineno <= len(lines) else ""
        )
        out.append(f"  line {frame.lineno}: {text}")
    head = "Traceback (your code):\n" + "\n".join(out) + "\n" if out else ""
    message = "".join(traceback.format_exception_only(type(exc), exc)).strip()
    return f"{head}{message}"[:4000]


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    """Execute one analysis job and return the JSON-safe outcome."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    memory_limited = _limit_memory(int(job["memory_limit_mb"]))
    df = pd.read_pickle(job["data_path"])  # written by the host, never user-supplied
    allowed = list(job["allowed_imports"])
    charts: list[str] = []
    chart_dir = Path(job["chart_dir"])

    def save_chart(fig: Any = None) -> str:
        """Save a matplotlib figure as the chart for this answer."""
        fig = fig if fig is not None else plt.gcf()
        if not job["charts_enabled"]:
            plt.close(fig)
            return ""
        name = f"{job['chart_prefix']}_{len(charts) + 1}.png"
        fig.savefig(chart_dir / name, dpi=int(job["chart_dpi"]), bbox_inches="tight")
        plt.close(fig)
        charts.append(name)
        return name

    def safe_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
        ok = level == 0 and (
            _module_allowed(name, allowed)
            or (fromlist and all(_module_allowed(f"{name}.{f}", allowed) for f in fromlist))
        )
        if not ok:
            raise ImportError(f"import of '{name}' is not allowed in the sandbox")
        return builtins.__import__(name, globals, locals, fromlist, level)

    def safe_getattr(obj, name, *default):
        if not isinstance(name, str) or name.startswith("_"):
            raise AttributeError("access to private attributes is not allowed")
        return getattr(obj, name, *default)

    safe_builtins = {name: getattr(builtins, name) for name in SAFE_BUILTINS}
    safe_builtins.update(
        {"__import__": safe_import, "getattr": safe_getattr, "hasattr": _safe_hasattr}
    )
    namespace: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "__name__": "__analysis__",
        "df": df,
        "pd": pd,
        "np": np,
        "plt": plt,
        "math": math,
        "save_chart": save_chart,
    }

    sink = _CappedWriter(int(job["max_output_bytes"]))
    error = None
    code = job["code"]
    try:
        compiled = compile(code, "<analysis>", "exec")
        with redirect_stdout(sink), redirect_stderr(sink):
            exec(compiled, namespace)  # noqa: S102 - this is the sandbox
    except MemoryError:
        error = f"MemoryError: the code exceeded the {job['memory_limit_mb']} MB memory limit"
    except BaseException as exc:  # report everything, including SystemExit
        error = _format_error(exc, code)

    outcome: dict[str, Any] = {
        "ok": False,
        "error": error,
        "stdout": sink.getvalue(),
        "output_truncated": sink.truncated,
        "result_kind": "none",
        "result": None,
        "result_truncated": False,
        "charts": charts,
        "memory_limited": memory_limited,
    }
    if error is None:
        if "result" not in namespace:
            outcome["error"] = "The code did not assign the final answer to a variable `result`."
        else:
            try:
                kind, value, truncated = to_jsonable(namespace["result"], int(job["max_rows"]))
                json.dumps(value)  # make sure it really is serialisable
            except Exception as exc:
                outcome["error"] = f"Could not serialise `result`: {type(exc).__name__}: {exc}"
            else:
                outcome.update(ok=True, result_kind=kind, result=value, result_truncated=truncated)
    plt.close("all")
    return outcome


def _safe_hasattr(obj: Any, name: str) -> bool:
    if not isinstance(name, str) or name.startswith("_"):
        raise AttributeError("access to private attributes is not allowed")
    return hasattr(obj, name)


def main(argv: list[str]) -> int:
    job_path = Path(argv[1])
    job = json.loads(job_path.read_text(encoding="utf-8"))
    outcome = run_job(job)
    Path(job["output_path"]).write_text(json.dumps(outcome), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
