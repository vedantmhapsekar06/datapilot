"""Load an uploaded CSV/XLSX into a DataFrame, enforcing the limits in `data:` config."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import pandas as pd

from datapilot import DataPilotError
from datapilot.config import DataConfig

logger = logging.getLogger(__name__)

_DATE_HINTS = ("date", "time", "timestamp", "day", "_at")


class DataLoadError(DataPilotError):
    """The upload is not a readable, in-limits table. The message is safe to show users."""


def validate_upload(file_name: str, size_bytes: int, config: DataConfig) -> str:
    """Check the file name and size before reading. Returns the lower-cased extension."""
    ext = Path(file_name).suffix.lower()
    if ext not in config.allowed_extensions:
        allowed = ", ".join(config.allowed_extensions)
        raise DataLoadError(f"Unsupported file type '{ext or 'none'}'. Upload one of: {allowed}.")
    if size_bytes == 0:
        raise DataLoadError("The file is empty.")
    if size_bytes > config.max_upload_mb * 1024 * 1024:
        raise DataLoadError(f"The file is larger than the {config.max_upload_mb} MB limit.")
    return ext


def load_table(path: Path, config: DataConfig) -> pd.DataFrame:
    """Read `path` into a DataFrame with clean string column names.

    Raises DataLoadError with a user-facing message for anything unreadable or over limits.
    """
    ext = validate_upload(path.name, path.stat().st_size, config)
    limit = config.max_rows + 1  # read one extra row to detect "too many rows"
    try:
        df = _read_csv(path, limit) if ext == ".csv" else _read_xlsx(path, limit)
    except DataLoadError:
        raise
    except Exception as exc:  # pandas raises many different types for bad files
        logger.info("Could not parse %s: %s", path.name, exc)
        raise DataLoadError(f"Could not read the file as {ext[1:].upper()}: {exc}") from exc

    if len(df) > config.max_rows:
        raise DataLoadError(f"The file has more than the {config.max_rows:,} row limit.")
    if df.empty or len(df.columns) == 0:
        raise DataLoadError("The file has no data rows.")

    df.columns = _clean_columns(df.columns)
    _parse_date_columns(df)
    return df


def _read_csv(path: Path, nrows: int) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(path, nrows=nrows, encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:  # pragma: no cover - latin-1 decodes any byte sequence
        raise DataLoadError("Could not decode the CSV file.")
    if len(df.columns) == 1 and ";" in str(df.columns[0]):
        df = pd.read_csv(path, nrows=nrows, encoding=encoding, sep=";")
    return df


def _read_xlsx(path: Path, nrows: int) -> pd.DataFrame:
    return pd.read_excel(path, nrows=nrows, engine="openpyxl")


def _clean_columns(columns: pd.Index) -> list[str]:
    """Make column names non-empty, unique strings."""
    seen: dict[str, int] = {}
    cleaned = []
    for i, col in enumerate(columns):
        name = str(col).strip()
        if not name or name.lower().startswith("unnamed:"):
            name = f"column_{i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        cleaned.append(name)
    return cleaned


def _parse_date_columns(df: pd.DataFrame) -> None:
    """Convert text columns whose name suggests a date and whose values mostly parse."""
    for col in df.columns:
        series = df[col]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        if not any(h in col.lower() for h in _DATE_HINTS):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(series, errors="coerce")
        if series.notna().sum() and parsed.notna().sum() >= 0.9 * series.notna().sum():
            df[col] = parsed
