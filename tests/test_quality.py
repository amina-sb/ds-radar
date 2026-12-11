import numpy as np
import pandas as pd
import pytest

from ds_radar.quality import cardinality_change, constant_change, missing_change


def test_missing_rates_and_delta() -> None:
    ref = [1.0] * 98 + [np.nan] * 2
    cur = [1.0] * 70 + [None] * 30
    res = missing_change(ref, cur)
    assert res.rate_reference == pytest.approx(0.02)
    assert res.rate_current == pytest.approx(0.30)
    assert res.delta == pytest.approx(0.28)
    assert res.p_value < 1e-6


def test_no_missing_anywhere() -> None:
    res = missing_change([1, 2, 3], [4, 5])
    assert (res.missing_reference, res.missing_current, res.delta, res.p_value) == (0, 0, 0.0, 1.0)


def test_small_snapshot_is_not_significant() -> None:
    # one missing value out of ten is not evidence of a change
    res = missing_change(["a"] * 10, ["a"] * 9 + [None])
    assert res.delta == pytest.approx(0.1)
    assert res.p_value > 0.5


def test_missing_markers() -> None:
    cur = pd.Series([pd.NaT, pd.Timestamp("2026-01-01"), None], dtype="datetime64[ns]")
    assert missing_change(pd.to_datetime(["2026-01-01"]), cur).missing_current == 2
    assert missing_change(pd.array([1, None], dtype="Int64"), [1]).missing_reference == 1


def test_empty_snapshot_raises() -> None:
    with pytest.raises(ValueError, match="at least one row"):
        missing_change([], [1])


def test_cardinality_new_and_vanished_categories() -> None:
    ref = ["US"] * 50 + ["CA"] * 30 + ["MX"] * 20
    cur = ["US"] * 50 + ["CA"] * 30 + ["BR"] * 15 + ["AR"] * 5 + [None] * 10
    res = cardinality_change(ref, cur)
    assert (res.n_unique_reference, res.n_unique_current) == (3, 4)
    assert res.new == ["BR", "AR"]
    assert res.vanished == ["MX"]
    assert res.new_share == pytest.approx(0.2)
    assert res.ratio == pytest.approx(4 / 3)


def test_cardinality_unchanged() -> None:
    res = cardinality_change([1, 2, 2, 3], [3, 1, 2])
    assert (res.new, res.vanished, res.new_share, res.ratio) == ([], [], 0.0, 1.0)


def test_cardinality_needs_values() -> None:
    with pytest.raises(ValueError, match="non-missing"):
        cardinality_change([None], ["a"])


def test_column_that_collapsed_to_one_value() -> None:
    ref = ["a"] * 60 + ["b"] * 40
    cur = ["a"] * 95 + [None] * 5
    res = constant_change(ref, cur)
    assert (res.n_unique_reference, res.n_unique_current) == (2, 1)
    assert (res.top_value_reference, res.top_share_reference) == ("a", pytest.approx(0.6))
    assert (res.top_value_current, res.top_share_current) == ("a", 1.0)
    assert res.became_constant


def test_constant_in_both_snapshots_is_not_a_change() -> None:
    res = constant_change([0.0, 0.0, np.nan], [0.0] * 5)
    assert res.constant_reference and res.constant_current
    assert not res.became_constant


def test_nearly_constant_column_reports_top_share() -> None:
    rng = np.random.default_rng(0)
    cur = np.where(rng.random(1_000) < 0.99, 0.0, rng.normal(size=1_000))
    res = constant_change(rng.normal(size=1_000), cur)
    assert not res.became_constant
    assert res.top_value_current == 0.0
    assert res.top_share_current > 0.98


def test_all_missing_snapshot_counts_as_constant() -> None:
    res = constant_change([1, 2, 3], [None, None])
    assert res.n_unique_current == 0
    assert res.top_value_current is None
    assert np.isnan(res.top_share_current)
    assert res.became_constant
