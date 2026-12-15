"""Loader and profiler."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datapilot.data import DataLoadError, build_profile, load_table, validate_upload
from datapilot.schemas import ColumnKind


def test_validate_upload_rejects_bad_type_and_size(settings):
    with pytest.raises(DataLoadError, match="Unsupported"):
        validate_upload("data.json", 10, settings.data)
    with pytest.raises(DataLoadError, match="empty"):
        validate_upload("data.csv", 0, settings.data)
    with pytest.raises(DataLoadError, match="MB limit"):
        validate_upload("data.csv", (settings.data.max_upload_mb + 1) * 1024 * 1024, settings.data)
    assert validate_upload("Data.CSV", 10, settings.data) == ".csv"


def test_load_csv_cleans_columns(tmp_path: Path, settings):
    path = tmp_path / "x.csv"
    path.write_text(",a,a, b \n1,2,3,4\n5,6,7,8\n", encoding="utf-8")
    df = load_table(path, settings.data)
    assert list(df.columns) == ["column_1", "a", "a.1", "b"]  # pandas de-duplicates headers


def test_load_xlsx(tmp_path: Path, settings, small_df):
    path = tmp_path / "x.xlsx"
    small_df.to_excel(path, index=False)
    df = load_table(path, settings.data)
    assert len(df) == 5 and "value" in df.columns


def test_load_parses_date_columns(tmp_path: Path, settings):
    path = tmp_path / "d.csv"
    path.write_text("order_date,amount\n2024-01-05,1\n2024-02-07,2\n", encoding="utf-8")
    df = load_table(path, settings.data)
    assert pd.api.types.is_datetime64_any_dtype(df["order_date"])


def test_load_rejects_too_many_rows(tmp_path: Path, settings):
    path = tmp_path / "big.csv"
    rows = settings.data.max_rows + 5
    path.write_text("a\n" + "\n".join("1" for _ in range(rows)), encoding="utf-8")
    with pytest.raises(DataLoadError, match="row limit"):
        load_table(path, settings.data)


def test_load_rejects_garbage_xlsx(tmp_path: Path, settings):
    path = tmp_path / "bad.xlsx"
    path.write_bytes(b"not really an excel file")
    with pytest.raises(DataLoadError, match="Could not read"):
        load_table(path, settings.data)


def test_profile_contents(settings):
    df = pd.DataFrame(
        {
            "age": [22.0, 38.0, np.nan, 35.0],
            "sex": ["male", "female", "female", "male"],
            "survived": [0, 1, 1, 0],
            "alone": [True, False, True, True],
            "when": pd.to_datetime(["2020-01-01", "2020-02-01", None, "2020-03-01"]),
        }
    )
    profile = build_profile(df, "t.csv", settings.profile)
    age = profile.column("age")
    assert age.kind is ColumnKind.NUMERIC
    assert (age.null_count, age.min, age.max) == (1, 22.0, 38.0)
    assert age.mean == pytest.approx(31.6667, rel=1e-4)
    sex = profile.column("sex")
    assert sex.kind is ColumnKind.CATEGORICAL
    assert {t.value for t in sex.top_values} == {"male", "female"}
    assert profile.column("survived").top_values  # low-cardinality numeric gets top values
    assert profile.column("alone").kind is ColumnKind.BOOLEAN
    assert profile.column("when").min == "2020-01-01T00:00:00"
    assert len(profile.sample_rows) == 4
    assert profile.sample_rows[2]["age"] is None  # NaN becomes null


def test_profile_schema_only_and_column_cap(settings):
    wide = pd.DataFrame({f"c{i}": [i] for i in range(settings.profile.max_columns + 7)})
    config = settings.profile.model_copy(update={"sample_rows": 0})
    profile = build_profile(wide, "wide.csv", config)
    assert len(profile.columns) == settings.profile.max_columns
    assert profile.omitted_columns == 7
    assert profile.n_cols == settings.profile.max_columns + 7
    assert profile.sample_rows == []


def test_profile_truncates_long_strings(settings):
    df = pd.DataFrame({"note": ["x" * 500, "y"]})
    profile = build_profile(df, "n.csv", settings.profile)
    assert len(profile.sample_rows[0]["note"]) == settings.profile.max_value_chars
