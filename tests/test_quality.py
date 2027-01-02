import itertools
from math import comb

import numpy as np
import pandas as pd
import pytest

from ds_radar.metrics import psi
from ds_radar.quality import (
    cardinality_change,
    constant_change,
    constant_change_from_sorted,
    duplicate_change,
    max_range_trim,
    missing_change,
    outside_range_p_value,
    range_change,
    sorted_values,
)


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
    assert res.p_value < 1e-6


def test_cardinality_unchanged() -> None:
    res = cardinality_change([1, 2, 2, 3], [3, 1, 2])
    assert (res.new, res.vanished, res.new_share, res.ratio) == ([], [], 0.0, 1.0)
    assert res.p_value == 1.0


def test_cardinality_of_a_category_dtype_counts_observed_values() -> None:
    dtype = pd.CategoricalDtype(["a", "b", "c"])
    ref = pd.Series(["a", "b", "c"] * 10, dtype=dtype)
    cur = pd.Series(["a", "a", "b"] * 10, dtype=dtype)
    res = cardinality_change(ref, cur)
    assert (res.n_unique_reference, res.n_unique_current) == (3, 2)
    assert res.vanished == ["c"]
    assert res.new == []


def test_new_category_against_a_small_reference_is_not_significant() -> None:
    # a 2% category can easily be absent from 20 reference rows (0.98**20 = 0.67)
    res = cardinality_change(["a"] * 20, ["a"] * 98 + ["b"] * 2)
    assert res.new == ["b"]
    assert res.p_value > 0.5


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


def test_numeric_top_value_matches_the_value_counts() -> None:
    rng = np.random.default_rng(3)
    values = pd.Series(rng.poisson(4.0, 5_000), dtype="Int64")
    values[rng.random(5_000) < 0.1] = pd.NA
    counts = values.value_counts()
    res = constant_change(values, values)
    assert res.n_unique_reference == len(counts)
    assert res.top_value_reference == counts.index[0]
    assert res.top_share_reference == pytest.approx(counts.iloc[0] / counts.sum())


@pytest.mark.parametrize("dtype", ["int64", "float64", "Int64", "uint8"])
def test_constant_change_from_sorted_matches_constant_change(dtype: str) -> None:
    rng = np.random.default_rng(8)
    ref = pd.Series(rng.poisson(3.0, 2_000), dtype=dtype)
    cur = pd.Series(rng.poisson(1.0, 500), dtype=dtype)
    if dtype in ("float64", "Int64"):  # the integer dtypes cannot hold a missing value
        ref[::7], cur[::11] = None, None
    shared = constant_change_from_sorted(sorted_values(ref), sorted_values(cur))
    assert shared == constant_change(ref, cur)
    # the float copy the drift checks use is still sorted
    x = sorted_values(ref).astype(np.float64)
    assert np.array_equal(x, np.sort(ref.dropna().to_numpy(dtype=np.float64)))


def test_numeric_tie_goes_to_the_smallest_value() -> None:
    res = constant_change([3.0, 1.0, 3.0, 1.0, np.nan, 2.0], [5, 5, 4])
    assert (res.n_unique_reference, res.top_value_reference) == (3, 1.0)
    assert res.top_share_reference == pytest.approx(0.4)
    assert (res.n_unique_current, res.top_value_current) == (2, 5)


def test_category_dtype_that_collapsed_to_one_value() -> None:
    dtype = pd.CategoricalDtype(["a", "b", "c"])
    res = constant_change(
        pd.Series(["a", "b", "c"], dtype=dtype), pd.Series(["b"] * 4, dtype=dtype)
    )
    assert (res.n_unique_reference, res.n_unique_current) == (3, 1)
    assert (res.top_value_current, res.top_share_current) == ("b", 1.0)
    assert res.became_constant


def test_all_missing_snapshot_counts_as_constant() -> None:
    res = constant_change([1, 2, 3], [None, None])
    assert res.n_unique_current == 0
    assert res.top_value_current is None
    assert np.isnan(res.top_share_current)
    assert res.became_constant


def test_duplicate_rows_after_a_double_load() -> None:
    ref = pd.DataFrame({"id": range(100), "amount": np.arange(100) * 1.5})
    # the last 20 rows of the batch were appended twice
    cur = pd.concat([ref, ref.tail(20)], ignore_index=True)
    res = duplicate_change(ref, cur)
    assert res.columns == ["id", "amount"]
    assert (res.duplicates_reference, res.duplicates_current) == (0, 20)
    assert res.rate_current == pytest.approx(20 / 120)
    assert res.p_value < 1e-4


def test_three_identical_rows_are_two_duplicates() -> None:
    df = pd.DataFrame({"a": [1, 1, 1, 2]})
    assert duplicate_change(df, df).duplicates_current == 2


def test_duplicates_ignore_columns_not_in_both_snapshots() -> None:
    ref = pd.DataFrame({"a": [1, 1, 2]})
    cur = pd.DataFrame({"a": [1, 1, 2], "loaded_at": [1, 2, 3]})
    res = duplicate_change(ref, cur)
    assert res.columns == ["a"]
    assert res.duplicates_current == 1


def test_duplicate_keys_with_subset() -> None:
    ref = pd.DataFrame({"id": [1, 2, 3], "v": [1.0, 2.0, 3.0]})
    cur = pd.DataFrame({"id": [1, 2, 2], "v": [1.0, 2.0, 2.5]})
    assert duplicate_change(ref, cur).duplicates_current == 0
    assert duplicate_change(ref, cur, subset=["id"]).duplicates_current == 1


def test_known_unique_column_skips_hashing_only_when_it_is_compared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ref = pd.DataFrame({"id": [1, 2, 3], "v": [1.0, 1.0, 2.0]})
    cur = pd.DataFrame({"id": [4, 5, 6], "v": [1.0, 1.0, 1.0]})
    hashed: list[int] = []
    original = pd.DataFrame.duplicated

    def counting(self: pd.DataFrame, *args: object, **kwargs: object) -> pd.Series:
        hashed.append(len(self))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "duplicated", counting)
    res = duplicate_change(ref, cur, unique_reference=["id"], unique_current=["id"])
    assert (res.duplicates_reference, res.duplicates_current, hashed) == (0, 0, [])
    res = duplicate_change(ref, cur, subset=["v"], unique_reference=["id"], unique_current=["id"])
    assert (res.duplicates_reference, res.duplicates_current, len(hashed)) == (1, 2, 2)


def test_missing_values_compare_equal_for_duplicates() -> None:
    df = pd.DataFrame({"a": [np.nan, np.nan], "b": [None, None]})
    assert duplicate_change(df, df).duplicates_reference == 1


def test_duplicate_change_validates_input() -> None:
    df = pd.DataFrame({"a": [1]})
    with pytest.raises(ValueError, match="not in both"):
        duplicate_change(df, df, subset=["b"])
    with pytest.raises(ValueError, match="no columns in common"):
        duplicate_change(df, pd.DataFrame({"b": [1]}))
    with pytest.raises(ValueError, match="at least one row"):
        duplicate_change(df.iloc[:0], df)


@pytest.mark.parametrize(("n", "m"), [(1, 3), (2, 1), (3, 4), (5, 5), (6, 2)])
def test_outside_range_p_value_matches_rank_enumeration(n: int, m: int) -> None:
    total = n + m
    counts = [0] * (m + 1)
    for ranks in itertools.combinations(range(total), n):
        counts[ranks[0] + total - 1 - ranks[-1]] += 1
    for k in range(m + 1):
        expected = sum(counts[k:]) / comb(total, n)
        assert outside_range_p_value(k, n, m) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    ("n", "m", "trim"), [(3, 3, 1), (4, 3, 1), (5, 4, 2), (7, 3, 2), (8, 5, 3)]
)
def test_trimmed_range_p_value_matches_rank_enumeration(n: int, m: int, trim: int) -> None:
    total = n + m
    counts = [0] * (m + 1)
    for ranks in itertools.combinations(range(total), n):
        # Current values below the (trim + 1)-th reference rank or above the
        # (trim + 1)-th from the top.
        lo, hi = ranks[trim], ranks[n - 1 - trim]
        counts[(lo - trim) + (total - 1 - hi - trim)] += 1
    for k in range(m + 1):
        expected = sum(counts[k:]) / comb(total, n)
        assert outside_range_p_value(k, n, m, trim) == pytest.approx(expected, abs=1e-12)


def test_trimmed_range_p_value_without_trim_is_the_closed_form() -> None:
    for n, m, k in [(50, 80, 3), (1_000, 200, 1), (10_000, 10_000, 9), (7, 40, 40)]:
        total = n + m
        closed = ((k + 1) * comb(total - 1 - k, n - 1) + comb(total - 1 - k, n)) / comb(total, n)
        assert outside_range_p_value(k, n, m, 0) == pytest.approx(closed, rel=1e-10)


def test_trimmed_range_count_has_the_expected_mean() -> None:
    # E[K] = 2 m (trim + 1) / (n + 1): the current values ranked before the
    # (2 trim + 2)-th of n reference values.
    n, m, trim = 30, 20, 2
    tail = [outside_range_p_value(k, n, m, trim) for k in range(1, m + 1)]
    assert sum(tail) == pytest.approx(2 * m * (trim + 1) / (n + 1), rel=1e-10)


def test_trimmed_range_p_value_rejects_bad_trims() -> None:
    assert max_range_trim(1) == 0 and max_range_trim(2) == 0 and max_range_trim(7) == 3
    with pytest.raises(ValueError, match="trim must be in"):
        outside_range_p_value(1, 6, 5, trim=3)
    with pytest.raises(ValueError, match="trim must be in"):
        outside_range_p_value(1, 6, 5, trim=-1)
    with pytest.raises(ValueError, match="integer"):
        outside_range_p_value(1, 6, 5, trim=1.0)  # type: ignore[arg-type]


def test_outside_range_p_value_edge_cases() -> None:
    assert outside_range_p_value(0, 1_000_000, 1_000_000) == 1.0
    assert outside_range_p_value(7, 1, 7) == pytest.approx(1.0)
    assert 0 < outside_range_p_value(60, 100_000, 100_000) < 1e-10
    assert outside_range_p_value(5_000, 10_000_000, 10_000_000) < 1e-300
    with pytest.raises(ValueError, match="k must be"):
        outside_range_p_value(4, 10, 3)
    with pytest.raises(ValueError, match="at least one value"):
        outside_range_p_value(0, 0, 3)


def test_outside_range_test_holds_its_level_under_no_change() -> None:
    rng = np.random.default_rng(3)
    p = np.array(
        [range_change(rng.normal(size=200), rng.normal(size=300)).p_value for _ in range(2_000)]
    )
    assert np.mean(p < 0.05) <= 0.06
    assert np.mean(p < 0.01) <= 0.015


def test_range_change_counts_values_below_and_above() -> None:
    res = range_change([1.0, 2.0, np.nan, 5.0], [0.5, 1.0, 3.0, 5.0, 6.0, 7.0, None])
    assert (res.reference_min, res.reference_max) == (1.0, 5.0)
    assert (res.current_min, res.current_max) == (0.5, 7.0)
    assert (res.below, res.above) == (1, 2)
    assert res.n_reference == 3 and res.n_current == 6
    assert res.share == pytest.approx(0.5)
    assert res.share_below == pytest.approx(1 / 6)


def test_trimmed_range_leaves_out_stray_reference_values() -> None:
    rng = np.random.default_rng(12)
    ref = rng.normal(100.0, 10.0, 2_000)
    ref[:2] = [1e9, -1e9]  # two stray values in the reference
    cur = rng.normal(100.0, 10.0, 2_000)
    cur[:40] = 5e6  # 2% of rows broken, all below the stray maximum
    plain = range_change(ref, cur)
    assert plain.above == 0 and plain.p_value == 1.0
    trimmed = range_change(ref, cur, trim=1)
    assert trimmed.trim == 1
    assert (trimmed.reference_min, trimmed.reference_max) == (-1e9, 1e9)
    assert trimmed.lower == np.sort(ref)[1] and trimmed.upper == np.sort(ref)[-2]
    assert trimmed.above >= 40 and trimmed.p_value < 1e-6


def test_range_change_without_trim_has_the_extremes_as_bounds() -> None:
    res = range_change([3.0, 1.0, 2.0], [0.0, 4.0])
    assert res.trim == 0
    assert (res.lower, res.upper) == (1.0, 3.0)


def test_range_trim_is_capped_where_the_bounds_meet() -> None:
    res = range_change([1.0, 5.0, 2.0, 4.0], [3.0, 6.0], trim=5)
    assert res.trim == 1
    assert (res.lower, res.upper) == (2.0, 4.0)
    assert res.above == 1
    one = range_change([2.0], [1.0, 2.0], trim=3)
    assert one.trim == 0 and one.below == 1
    with pytest.raises(ValueError, match="non-negative integer"):
        range_change([1.0, 2.0], [1.0], trim=-1)


def test_trimmed_range_test_holds_its_level_under_no_change() -> None:
    rng = np.random.default_rng(4)
    p = np.array(
        [
            range_change(rng.normal(size=200), rng.normal(size=300), trim=3).p_value
            for _ in range(2_000)
        ]
    )
    assert np.mean(p < 0.05) <= 0.06
    assert np.mean(p < 0.01) <= 0.015


def test_range_change_reads_nullable_integers() -> None:
    ref = pd.array([300, 500, None, 850], dtype="Int64")
    cur = pd.array([None, 299, 600], dtype="Int64")
    res = range_change(ref, cur)
    assert (res.below, res.above, res.n_current) == (1, 0, 2)


def test_range_change_needs_values_in_both_snapshots() -> None:
    with pytest.raises(ValueError, match="non-missing"):
        range_change([np.nan, np.nan], [1.0])


def test_unit_error_in_few_rows_is_out_of_range_but_barely_moves_psi() -> None:
    rng = np.random.default_rng(8)
    ref = rng.lognormal(11.0, 0.5, 5_000)
    cur = rng.lognormal(11.0, 0.5, 5_000)
    cur[:250] /= 1_000  # 5% of rows reported in thousands
    res = range_change(ref, cur)
    assert res.share_below == pytest.approx(0.05, abs=0.002)
    assert res.p_value < 1e-50
    assert psi(ref, cur).statistic < 0.1
