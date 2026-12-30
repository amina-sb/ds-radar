import numpy as np
import pandas as pd
import pytest

from ds_radar.binning import (
    ColumnKind,
    bin_categorical,
    bin_columns,
    bin_counts,
    bin_numeric,
    infer_kind,
    quantile_edges,
    value_counts,
)


def test_infer_kind() -> None:
    assert infer_kind([1, 2, 3]) is ColumnKind.NUMERIC
    assert infer_kind(np.array([0.5, np.nan])) is ColumnKind.NUMERIC
    assert infer_kind(["a", "b"]) is ColumnKind.CATEGORICAL
    assert infer_kind([True, False]) is ColumnKind.CATEGORICAL
    assert infer_kind(pd.Series(["x", "y"], dtype="category")) is ColumnKind.CATEGORICAL


def test_quantile_edges_split_reference_evenly() -> None:
    x = np.arange(1, 101, dtype=float)
    edges = quantile_edges(x, n_bins=4)
    np.testing.assert_array_equal(edges, [25.0, 50.0, 75.0])
    np.testing.assert_array_equal(bin_counts(x, edges), [25, 25, 25, 25])


def test_quantile_edges_collapse_ties() -> None:
    x = np.array([0] * 70 + [1] * 30, dtype=float)
    edges = quantile_edges(x, n_bins=10)
    np.testing.assert_array_equal(edges, [0.0, 1.0])
    np.testing.assert_array_equal(bin_counts(x, edges), [70, 30, 0])


def test_bins_are_right_closed_and_open_ended() -> None:
    edges = np.array([0.0, 1.0])
    np.testing.assert_array_equal(bin_counts([-5, 0, 0.5, 1, 1.01, 99], edges), [2, 2, 2])


def test_missing_values_are_dropped() -> None:
    b = bin_numeric([1.0, 2.0, np.nan, 3.0, 4.0], [np.nan, 10.0], n_bins=2)
    assert b.n_reference == 4
    assert b.n_current == 1
    assert b.labels[-1] == float("inf")


def test_all_missing_raises() -> None:
    with pytest.raises(ValueError, match="reference"):
        quantile_edges([np.nan, np.nan])
    with pytest.raises(ValueError, match="current"):
        bin_categorical(["a"], [None, np.nan])


def test_n_bins_must_be_at_least_two() -> None:
    with pytest.raises(ValueError, match="n_bins"):
        quantile_edges([1.0, 2.0], n_bins=1)


def test_categorical_union_with_unseen_categories() -> None:
    b = bin_categorical(["a", "a", "b", None], ["b", "c", "c", "a"])
    assert b.labels == ["a", "b", "c"]
    np.testing.assert_array_equal(b.reference, [2, 1, 0])
    np.testing.assert_array_equal(b.current, [1, 1, 2])


def test_categorical_dtype_bins_only_observed_categories() -> None:
    dtype = pd.CategoricalDtype(["a", "b", "c", "d"])
    b = bin_categorical(pd.Series(["a", "b", "a"], dtype=dtype), pd.Series(["b", "c"], dtype=dtype))
    assert b.labels == ["a", "b", "c"]
    np.testing.assert_array_equal(b.reference, [2, 1, 0])
    np.testing.assert_array_equal(b.current, [0, 1, 1])


def test_value_counts_most_frequent_first_ties_in_order_of_appearance() -> None:
    counts = value_counts(["b", None, "c", "a", "c", "a", np.nan])
    assert counts.index.tolist() == ["c", "a", "b"]
    assert counts.tolist() == [2, 2, 1]
    assert value_counts([None, np.nan]).empty


def test_value_counts_leave_out_unused_categories() -> None:
    values = pd.Series(["x", "x", None], dtype=pd.CategoricalDtype(["x", "y"]))
    counts = value_counts(values)
    assert counts.index.tolist() == ["x"]
    assert counts.tolist() == [2]


def test_bin_columns_dispatch_and_override() -> None:
    assert bin_columns([1.0, 2.0, 3.0], [2.0]).kind is ColumnKind.NUMERIC
    b = bin_columns([1, 2, 2], [3, 2], kind="categorical")
    assert b.kind is ColumnKind.CATEGORICAL
    assert b.labels == [2, 1, 3]
