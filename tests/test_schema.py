import numpy as np
import pandas as pd
import pytest

from ds_radar.schema import DtypeChange, schema_diff


def test_identical_schemas() -> None:
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    diff = schema_diff(df, df.copy())
    assert diff.unchanged
    assert diff.common == ["a", "b"]


def test_added_removed_and_reordered_columns() -> None:
    ref = pd.DataFrame({"id": [1], "age": [30], "city": ["x"]})
    cur = pd.DataFrame({"city": ["x"], "id": [1], "income": [1.0]})
    diff = schema_diff(ref, cur)
    assert diff.added == ["income"]
    assert diff.removed == ["age"]
    assert diff.common == ["id", "city"]
    assert diff.dtype_changes == []
    assert not diff.unchanged


def test_dtype_changes_and_kind_changes() -> None:
    ref = pd.DataFrame({"n": [1, 2], "code": [10, 20], "flag": [True, False]})
    cur = pd.DataFrame(
        {"n": [1.0, np.nan], "code": ["10", "20"], "flag": pd.Series([True, None], dtype=object)}
    )
    changes = {c.column: c for c in schema_diff(ref, cur).dtype_changes}
    assert changes["n"] == DtypeChange("n", "int64", "float64", kind_changed=False)
    assert changes["code"].kind_changed
    # bool -> object is a dtype change but both are categorical
    assert not changes["flag"].kind_changed


def test_duplicate_column_names_are_rejected() -> None:
    ref = pd.DataFrame([[1, 2]], columns=["a", "a"])
    with pytest.raises(ValueError, match="duplicate"):
        schema_diff(ref, pd.DataFrame({"a": [1]}))


def test_datetime_and_extension_dtypes() -> None:
    ref = pd.DataFrame({"t": pd.to_datetime(["2026-01-01"]), "k": pd.array([1], dtype="Int64")})
    cur = pd.DataFrame({"t": pd.to_datetime(["2026-01-01"]).tz_localize("UTC"), "k": [1.5]})
    changes = {c.column: c for c in schema_diff(ref, cur).dtype_changes}
    assert set(changes) == {"t", "k"}
    assert not changes["k"].kind_changed


def test_non_string_column_names_match_by_string() -> None:
    ref = pd.DataFrame({0: [1], 1: [2]})
    cur = pd.DataFrame({"0": [1], "2": [3]})
    diff = schema_diff(ref, cur)
    assert (diff.common, diff.added, diff.removed) == (["0"], ["2"], ["1"])
