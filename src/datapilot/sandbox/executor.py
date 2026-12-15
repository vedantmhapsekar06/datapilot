"""Run generated code in a separate, restricted Python process.

Layers (none is a hard security boundary on its own):
1. AST checks (ast_checks.py) reject forbidden imports, builtins, dunders and file IO up front.
2. A fresh `python -I` subprocess with a scrubbed environment (no API keys, no PYTHONPATH).
3. A temporary working directory that is deleted afterwards.
4. Restricted builtins and an import allowlist inside the child (runner.py).
5. A wall-clock timeout, a cap on captured output, and a memory limit where the OS allows it.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from pathlib import Path

from datapilot.config import SandboxConfig
from datapilot.sandbox import runner as runner_module
from datapilot.sandbox.ast_checks import check_code
from datapilot.schemas import ExecutionResult, ResultKind

logger = logging.getLogger(__name__)

RUNNER_PATH = Path(runner_module.__file__).resolve()


class Executor(ABC):
    """Runs analysis code against a pickled DataFrame and returns an ExecutionResult."""

    @abstractmethod
    def execute(
        self,
        code: str,
        data_path: Path,
        *,
        chart_dir: Path,
        chart_prefix: str,
        charts_enabled: bool = True,
    ) -> ExecutionResult:
        """Run `code` with `df` loaded from `data_path`. Never raises for bad code."""


class SubprocessExecutor(Executor):
    """The default executor: one short-lived subprocess per run."""

    def __init__(self, config: SandboxConfig, mpl_config_dir: Path | None = None) -> None:
        self.config = config
        self.mpl_config_dir = mpl_config_dir

    def execute(
        self,
        code: str,
        data_path: Path,
        *,
        chart_dir: Path,
        chart_prefix: str,
        charts_enabled: bool = True,
    ) -> ExecutionResult:
        violations = check_code(code, self.config.allowed_imports)
        if violations:
            return ExecutionResult(
                ok=False,
                blocked=True,
                error="Blocked by static safety checks:\n- " + "\n- ".join(violations),
            )

        chart_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="datapilot_run_") as tmp:
            work = Path(tmp)
            output_path = work / "output.json"
            job_path = work / "job.json"
            job = {
                "code": code,
                "data_path": str(data_path.resolve()),
                "output_path": str(output_path),
                "chart_dir": str(chart_dir.resolve()),
                "chart_prefix": chart_prefix,
                "charts_enabled": charts_enabled,
                "chart_dpi": self.config.chart_dpi,
                "allowed_imports": list(self.config.allowed_imports),
                "max_output_bytes": self.config.max_output_bytes,
                "max_rows": self.config.max_result_rows,
                "memory_limit_mb": self.config.memory_limit_mb,
            }
            job_path.write_text(json.dumps(job), encoding="utf-8")
            try:
                proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
                    [sys.executable, "-I", str(RUNNER_PATH), str(job_path)],
                    cwd=work,
                    env=self._scrubbed_env(work),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=self.config.timeout_s,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except subprocess.TimeoutExpired:
                return ExecutionResult(
                    ok=False,
                    timed_out=True,
                    duration_ms=_ms_since(started),
                    error=(
                        f"Timed out after {self.config.timeout_s:g}s. Avoid loops over rows; "
                        "use vectorised pandas operations."
                    ),
                )
            duration = _ms_since(started)
            stderr = self._cap(proc.stderr.decode("utf-8", errors="replace"))
            if not output_path.exists():
                logger.warning("Sandbox crashed with exit code %s", proc.returncode)
                return ExecutionResult(
                    ok=False,
                    exit_code=proc.returncode,
                    stderr=stderr,
                    duration_ms=duration,
                    error=(
                        f"The sandbox process crashed (exit code {proc.returncode}). "
                        f"{stderr[-800:]}"
                    ).strip(),
                )
            outcome = json.loads(output_path.read_text(encoding="utf-8"))

        return ExecutionResult(
            ok=bool(outcome["ok"]),
            exit_code=proc.returncode,
            stdout=outcome["stdout"],
            stderr=stderr,
            output_truncated=bool(outcome["output_truncated"]),
            result_kind=ResultKind(outcome["result_kind"]),
            result=outcome["result"],
            chart_paths=list(outcome["charts"]),
            duration_ms=duration,
            error=outcome["error"],
        )

    def _cap(self, text: str) -> str:
        cap = self.config.max_output_bytes
        return text if len(text) <= cap else text[:cap] + "\n[output truncated]"

    def _scrubbed_env(self, work: Path) -> dict[str, str]:
        """A minimal environment: no API keys, no PYTHONPATH, temp dirs inside `work`."""
        env = {
            "TEMP": str(work),
            "TMP": str(work),
            "TMPDIR": str(work),
            "HOME": str(work),
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(self.mpl_config_dir or work),
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if os.name == "nt":  # Windows needs these for Python and numpy to start
            for key in ("SYSTEMROOT", "WINDIR"):
                if key in os.environ:
                    env[key] = os.environ[key]
        if self.mpl_config_dir:
            self.mpl_config_dir.mkdir(parents=True, exist_ok=True)
        return env


def _ms_since(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
