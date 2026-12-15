"""Static safety checks run on generated code before it is ever executed.

This is the first of several layers (see sandbox/executor.py). It is a blocklist plus an import
allowlist, so it cannot prove code safe; it stops the obvious and common escape routes.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable

# Builtins that give code execution, file access, or introspection of the runtime.
FORBIDDEN_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "input",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "help",
        "exit",
        "quit",
        "setattr",
        "delattr",
        "memoryview",
        "__builtins__",
    }
)

# getattr/hasattr are allowed only with a literal, non-underscore attribute name.
ATTRIBUTE_FUNCS = frozenset({"getattr", "hasattr"})

# Attributes that read or write files, run expressions, or reach the OS.
FORBIDDEN_ATTRS = frozenset(
    {
        # pandas file IO
        "read_csv",
        "read_excel",
        "read_json",
        "read_pickle",
        "read_parquet",
        "read_feather",
        "read_orc",
        "read_hdf",
        "read_html",
        "read_xml",
        "read_sql",
        "read_sql_query",
        "read_sql_table",
        "read_table",
        "read_fwf",
        "read_clipboard",
        "read_sas",
        "read_spss",
        "read_stata",
        "to_csv",
        "to_excel",
        "to_pickle",
        "to_parquet",
        "to_feather",
        "to_hdf",
        "to_sql",
        "to_stata",
        "to_clipboard",
        "to_orc",
        "to_json",
        "to_html",
        "to_xml",
        # numpy file IO
        "load",
        "save",
        "savez",
        "savez_compressed",
        "savetxt",
        "loadtxt",
        "genfromtxt",
        "fromfile",
        "tofile",
        "memmap",
        "DataSource",
        "ctypeslib",
        # matplotlib file IO (charts must go through save_chart)
        "savefig",
        "imread",
        "imsave",
        # expression evaluation and OS access
        "eval",
        "system",
        "popen",
    }
)

# Submodules of allowed packages that reach C, the file system, or build tooling.
FORBIDDEN_MODULE_PARTS = frozenset({"ctypeslib", "f2py", "distutils", "testing", "io", "_core"})

_DUNDER_STRING = re.compile(r"__\w+__")


def _module_allowed(name: str, allowed: Iterable[str]) -> bool:
    if any(part in FORBIDDEN_MODULE_PARTS for part in name.split(".")):
        return False
    return any(name == a or name.startswith(a + ".") for a in allowed)


def check_code(code: str, allowed_imports: Iterable[str]) -> list[str]:
    """Return a list of human-readable violations. An empty list means the code may run."""
    allowed = tuple(allowed_imports)
    try:
        tree = ast.parse(code, filename="<analysis>")
    except SyntaxError as exc:
        return [f"SyntaxError on line {exc.lineno}: {exc.msg}"]

    violations: list[str] = []

    def add(node: ast.AST, message: str) -> None:
        violations.append(f"line {getattr(node, 'lineno', '?')}: {message}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _module_allowed(alias.name, allowed):
                    add(node, f"import of '{alias.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                add(node, "relative imports are not allowed")
            elif not _module_allowed(module, allowed) and not all(
                _module_allowed(f"{module}.{a.name}", allowed) for a in node.names
            ):
                add(node, f"import from '{module}' is not allowed")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                add(node, f"use of '{node.id}' is not allowed")
            elif node.id.startswith("__"):
                add(node, f"dunder name '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                add(node, f"dunder attribute '.{node.attr}' is not allowed")
            elif node.attr in FORBIDDEN_ATTRS:
                add(node, f"'.{node.attr}' is not allowed (file, OS or eval access)")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in ATTRIBUTE_FUNCS:
                name_arg = node.args[1] if len(node.args) > 1 else None
                if not (isinstance(name_arg, ast.Constant) and isinstance(name_arg.value, str)):
                    add(node, f"{func.id}() needs a literal attribute name")
                elif name_arg.value.startswith("_"):
                    add(node, f"{func.id}() on private name '{name_arg.value}' is not allowed")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _DUNDER_STRING.search(node.value)
        ):
            add(node, "strings containing dunder names are not allowed")
        elif isinstance(node, ast.ClassDef):
            add(node, "class definitions are not allowed")
        elif isinstance(node, ast.Global | ast.Nonlocal):
            add(node, "global/nonlocal statements are not allowed")
    return violations
