"""Helpers shared by the agents: compact profile rendering and code extraction."""

from __future__ import annotations

import json
import re

from datapilot.schemas import DataProfile

_CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def render_profile(profile: DataProfile) -> str:
    """Render the profile as compact text for prompts (fewer tokens than raw JSON)."""
    lines = [f"File: {profile.file_name} ({profile.n_rows} rows x {profile.n_cols} columns)"]
    if profile.omitted_columns:
        lines.append(f"Note: {profile.omitted_columns} further columns are not shown.")
    lines.append("Columns:")
    for col in profile.columns:
        parts = [f"nulls {col.null_count}", f"unique {col.unique_count}"]
        if col.min is not None:
            parts.append(f"min {col.min}")
        if col.max is not None:
            parts.append(f"max {col.max}")
        if col.mean is not None:
            parts.append(f"mean {col.mean}")
        line = f'- "{col.name}" ({col.dtype}, {col.kind}): ' + ", ".join(parts)
        if col.top_values:
            top = ", ".join(f"{json.dumps(t.value)} ({t.count})" for t in col.top_values)
            line += f"; top values: {top}"
        lines.append(line)
    if profile.sample_rows:
        lines.append(f"Sample rows ({len(profile.sample_rows)}):")
        lines.extend(
            json.dumps(row, ensure_ascii=False, default=str) for row in profile.sample_rows
        )
    return "\n".join(lines)


def extract_code(text: str) -> str:
    """Pull Python code out of a model reply (fenced block preferred, else the raw text)."""
    blocks = _CODE_BLOCK.findall(text)
    if blocks:
        return max(blocks, key=len).strip()
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else ""
    return stripped.strip()
