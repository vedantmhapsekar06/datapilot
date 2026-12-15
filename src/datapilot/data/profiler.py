"""Build the compact DataProfile that is the only view of the data the LLM ever gets."""

from __future__ import annotations

import pandas as pd

from datapilot.config import ProfileConfig
from datapilot.sandbox.runner import json_scalar
from datapilot.schemas import ColumnKind, ColumnProfile, DataProfile, TopValue

_LOW_CARDINALITY_NUMERIC = 10  # numeric columns with this many values or fewer get top values


def build_profile(df: pd.DataFrame, file_name: str, config: ProfileConfig) -> DataProfile:
    """Summarise `df`: per-column stats, capped at `config.max_columns`, plus sample rows."""
    columns = list(df.columns)
    kept = columns[: config.max_columns]
    profiles = [_profile_column(df[col], col, config) for col in kept]
    sample_rows = (
        [
            {col: _clip(json_scalar(row[col]), config.max_value_chars) for col in kept}
            for _, row in df[kept].head(config.sample_rows).iterrows()
        ]
        if config.sample_rows > 0
        else []
    )
    return DataProfile(
        file_name=file_name,
        n_rows=len(df),
        n_cols=len(columns),
        columns=profiles,
        omitted_columns=max(0, len(columns) - len(kept)),
        sample_rows=sample_rows,
    )


def column_kind(series: pd.Series) -> ColumnKind:
    """Classify a column for planning purposes."""
    if pd.api.types.is_bool_dtype(series):
        return ColumnKind.BOOLEAN
    if pd.api.types.is_numeric_dtype(series):
        return ColumnKind.NUMERIC
    if pd.api.types.is_datetime64_any_dtype(series):
        return ColumnKind.DATETIME
    non_null = series.dropna()
    unique = non_null.nunique()
    if unique <= 50 or (len(non_null) and unique / len(non_null) < 0.5):
        return ColumnKind.CATEGORICAL
    return ColumnKind.TEXT


def _profile_column(series: pd.Series, name: str, config: ProfileConfig) -> ColumnProfile:
    kind = column_kind(series)
    non_null = series.dropna()
    unique = int(non_null.nunique())
    profile: dict = {
        "name": name,
        "dtype": str(series.dtype),
        "kind": kind,
        "null_count": int(series.isna().sum()),
        "unique_count": unique,
    }
    if kind is ColumnKind.NUMERIC and len(non_null):
        profile["min"] = _round(non_null.min())
        profile["max"] = _round(non_null.max())
        profile["mean"] = _round(non_null.mean())
    elif kind is ColumnKind.DATETIME and len(non_null):
        profile["min"] = json_scalar(non_null.min())
        profile["max"] = json_scalar(non_null.max())

    wants_top = kind in (ColumnKind.CATEGORICAL, ColumnKind.BOOLEAN) or (
        kind is ColumnKind.NUMERIC and unique <= _LOW_CARDINALITY_NUMERIC
    )
    if wants_top and config.top_values > 0:
        counts = non_null.value_counts().head(config.top_values)
        profile["top_values"] = [
            TopValue(value=str(_clip(json_scalar(v), config.max_value_chars)), count=int(c))
            for v, c in counts.items()
        ]
    return ColumnProfile(**profile)


def _round(value: object) -> float | None:
    scalar = json_scalar(value)
    if isinstance(scalar, bool) or not isinstance(scalar, int | float):
        return None
    return float(f"{scalar:.6g}")


def _clip(value: object, limit: int) -> object:
    if isinstance(value, str) and len(value) > limit:
        return value[: limit - 1] + "…"
    return value
