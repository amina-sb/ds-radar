import json

import numpy as np
import pandas as pd
import pytest
from synthetic import customers, drifted

from ds_radar import Comparison, Thresholds, compare
from ds_radar.metrics import chi_square_from_counts, psi_from_counts
from ds_radar.periods import PeriodComparison, compare_periods
from ds_radar.render import to_html, to_markdown, to_text
from ds_radar.render_periods import periods_to_html, periods_to_markdown, periods_to_text
from ds_radar.report import (
    SCHEMA_VERSION,
    _scalar,
    bins_from_dict,
    comparison_from_dict,
    periods_from_dict,
    periods_to_dict,
    periods_to_json,
    to_dict,
    to_json,
)


@pytest.fixture(scope="module")
def drifted_comparison() -> Comparison:
    rng = np.random.default_rng(0)
    return compare(customers(rng, 5_000, 0, "2026-10-01"), drifted(rng, 5_000, 5_000, "2026-11-01"))


def test_round_trips_through_strict_json(drifted_comparison: Comparison) -> None:
    text = to_json(drifted_comparison)
    data = json.loads(text)
    assert data == to_dict(drifted_comparison)
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["status"] == "drift"


def test_summary_matches_the_comparison(drifted_comparison: Comparison) -> None:
    data = to_dict(drifted_comparison)
    summary = data["summary"]
    assert summary["columns_compared"] == len(drifted_comparison.columns)
    assert sum(summary["columns_by_status"].values()) == summary["columns_compared"]
    assert summary["flagged"] == drifted_comparison.flagged()
    assert summary["columns_skipped"] == 2  # customer_id and signup_at
    assert data["schema"]["removed"] == ["legacy_flag"]
    assert {f["check"] for f in data["table_findings"]} == {"removed_column", "duplicates"}


def test_table_findings_name_their_column(drifted_comparison: Comparison) -> None:
    by_check = {f["check"]: f for f in to_dict(drifted_comparison)["table_findings"]}
    assert by_check["removed_column"]["column"] == "legacy_flag"
    assert by_check["duplicates"]["column"] is None


def test_column_entries(drifted_comparison: Comparison) -> None:
    cols = {c["column"]: c for c in to_dict(drifted_comparison)["columns"]}
    plan = cols["plan"]
    assert plan["kind"] == "categorical"
    assert plan["cardinality"]["new"] == ["trial"]
    assert plan["cardinality"]["n_new"] == 1
    assert set(plan["drift"]) == {"psi", "chi_square"}
    assert cols["age"]["cardinality"] is None
    assert plan["range"] is None
    age_range = cols["age"]["range"]
    assert age_range["reference_min"] <= age_range["reference_max"]
    assert age_range["below"] + age_range["above"] >= 0
    assert 0 <= age_range["p_value"] <= 1
    assert set(cols["age"]["drift"]) == {"psi", "chi_square", "ks"}
    assert cols["age"]["drift"]["ks"]["p_value"] < 0.01
    assert cols["customer_id"]["skipped"].startswith("identifier-like")
    assert cols["customer_id"]["drift"] == {}
    assert cols["device"]["constant"]["top_value_current"] == "web"


def test_category_lists_are_capped_but_counts_are_not() -> None:
    ref = pd.DataFrame({"city": ["a", "b"] * 50})
    cur = pd.DataFrame({"city": [f"c{i}" for i in range(30)] + ["a"] * 70})
    col = to_dict(compare(ref, cur), max_values=5)["columns"][0]
    assert col["cardinality"]["n_new"] == 30
    assert len(col["cardinality"]["new"]) == 5
    assert col["cardinality"]["vanished"] == ["b"]
    with pytest.raises(ValueError):
        to_dict(compare(ref, cur), max_values=-1)


def test_all_missing_column_has_null_shares() -> None:
    ref = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    cur = pd.DataFrame({"x": [np.nan] * 4})
    col = json.loads(to_json(compare(ref, cur)))["columns"][0]
    assert col["constant"]["top_share_current"] is None
    assert col["constant"]["top_value_current"] is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.int64(3), 3),
        (np.float32(0.5), 0.5),
        (np.bool_(True), True),
        (float("nan"), None),
        (float("inf"), None),
        (pd.NaT, None),
        (pd.NA, None),
        (pd.Timestamp("2026-11-01 12:00"), "2026-11-01T12:00:00"),
        (("a", 1), "('a', 1)"),
    ],
)
def test_scalar_conversion(value: object, expected: object) -> None:
    assert _scalar(value) == expected


def test_infinite_range_bounds_become_null() -> None:
    ref = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.inf] * 10})
    cur = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0] * 10})
    entry = to_dict(compare(ref, cur))["columns"][0]["range"]
    assert entry["reference_max"] is None
    assert entry["current_max"] == 4.0
    assert entry["above"] == 0
    json.dumps(entry, allow_nan=False)


def test_multivariate_entry() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(3)
    ref = customers(rng, 2_000, 0, "2026-10-01")
    cur = customers(rng, 2_000, 2_000, "2026-11-01")
    data = json.loads(to_json(compare(ref, cur, multivariate=True)))
    mv = data["multivariate"]
    assert set(mv) == {"auc", "p_value", "n_train", "n_test", "columns", "importance"}
    assert mv["columns"] and sorted(e["column"] for e in mv["importance"]) == sorted(mv["columns"])
    drops = [e["auc_drop"] for e in mv["importance"]]
    assert drops == sorted(drops, reverse=True)
    assert data["table_findings"][-1]["check"] == "multivariate"


def test_multivariate_is_null_when_not_requested(drifted_comparison: Comparison) -> None:
    assert to_dict(drifted_comparison)["multivariate"] is None


def test_bins_are_null_unless_requested(drifted_comparison: Comparison) -> None:
    assert all(c["bins"] is None for c in to_dict(drifted_comparison)["columns"])


def test_stored_bins_reproduce_the_drift_statistics(drifted_comparison: Comparison) -> None:
    data = json.loads(to_json(drifted_comparison, bins=True))
    checked = 0
    for col in data["columns"]:
        bins = bins_from_dict(col)
        if not col["drift"]:
            assert bins is None  # skipped or not comparable
            continue
        assert bins is not None
        original = drifted_comparison.column(col["column"]).bins
        assert original is not None
        np.testing.assert_array_equal(bins.reference, original.reference)
        np.testing.assert_array_equal(bins.current, original.current)
        assert psi_from_counts(bins.reference, bins.current) == col["drift"]["psi"]["statistic"]
        chi = chi_square_from_counts(bins.reference, bins.current)
        assert chi.statistic == col["drift"]["chi_square"]["statistic"]
        assert chi.p_value == col["drift"]["chi_square"]["p_value"]
        checked += 1
    assert checked >= 3


def test_numeric_bins_keep_edges_and_the_open_last_bin() -> None:
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"x": rng.normal(0.0, 1.0, 100)})
    cur = pd.DataFrame({"x": rng.normal(0.5, 1.0, 100)})
    res = compare(ref, cur)
    col = to_dict(res, bins=True)["columns"][0]
    assert len(col["bins"]["edges"]) == 9
    assert sum(col["bins"]["current"]) == 100
    bins = bins_from_dict(col)
    assert bins is not None
    assert bins.labels == res.column("x").bins.labels  # type: ignore[union-attr]
    assert bins.labels[-1] == float("inf")


def test_infinite_edges_are_written_as_strings() -> None:
    ref = pd.DataFrame({"x": [1.0, np.inf] * 50})
    cur = pd.DataFrame({"x": [1.0, 2.0] * 50})
    text = to_json(compare(ref, cur), bins=True)
    col = json.loads(text)["columns"][0]
    assert "inf" in col["bins"]["edges"]
    bins = bins_from_dict(col)
    assert bins is not None and np.isinf(bins.labels).sum() == 2


def test_categorical_bins_list_every_category() -> None:
    ref = pd.DataFrame({"city": ["a", "b"] * 50})
    cur = pd.DataFrame({"city": [f"c{i}" for i in range(30)] + ["a"] * 70})
    col = to_dict(compare(ref, cur), max_values=5, bins=True)["columns"][0]
    assert col["bins"]["labels"][:2] == ["a", "b"]
    assert len(col["bins"]["labels"]) == 32  # not capped by max_values
    assert col["bins"]["reference"][:2] == [50, 50]


def test_bins_from_dict_rejects_mismatched_counts() -> None:
    entry = {
        "column": "x",
        "kind": "categorical",
        "bins": {"labels": ["a", "b"], "reference": [1, 2], "current": [3]},
    }
    with pytest.raises(ValueError, match="2 bins"):
        bins_from_dict(entry)


def test_period_reports_pass_bins_on() -> None:
    rng = np.random.default_rng(5)
    ref = customers(rng, 1_000, 0, "2026-10-01")
    cur = customers(rng, 1_000, 1_000, "2026-11-01")
    res = compare_periods(ref, cur, time_column="signup_at", freq="W", min_rows=50)
    data = periods_to_dict(res, bins=True)
    compared = [p["comparison"] for p in data["periods"] if p["comparison"] is not None]
    assert compared
    assert any(c["bins"] is not None for p in compared for c in p["columns"])
    assert all(
        c["bins"] is None
        for p in periods_to_dict(res)["periods"]
        if p["comparison"] is not None
        for c in p["comparison"]["columns"]
    )


# ------------------------------------------------------------- reading back


def _read_back(comparison: Comparison, **kwargs: object) -> Comparison:
    return comparison_from_dict(json.loads(to_json(comparison, **kwargs)))  # type: ignore[arg-type]


def test_read_back_report_renders_like_the_comparison(drifted_comparison: Comparison) -> None:
    back = _read_back(drifted_comparison, bins=True)
    assert back.status is drifted_comparison.status
    assert back.flagged() == drifted_comparison.flagged()
    assert to_text(back, verbose=True) == to_text(drifted_comparison, verbose=True)
    assert to_markdown(back) == to_markdown(drifted_comparison)
    assert to_html(back) == to_html(drifted_comparison)
    assert to_dict(back, bins=True) == to_dict(drifted_comparison, bins=True)


def test_read_back_without_bins_has_no_charts(drifted_comparison: Comparison) -> None:
    back = _read_back(drifted_comparison)
    assert all(c.bins is None for c in back.columns)
    page = to_html(back)
    assert 'class="dist"' not in page
    assert to_markdown(back) == to_markdown(drifted_comparison)


def test_read_back_keeps_the_trimmed_range() -> None:
    # Repeated values in no particular order, so the column is not taken for a key.
    values = np.tile([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0], 10)
    ref = pd.DataFrame({"x": np.r_[values, 1e6, 0.0]})
    cur = pd.DataFrame({"x": np.r_[values[:95], np.full(5, 500.0)]})
    comparison = compare(ref, cur, thresholds=Thresholds(range_trim=1))
    entry = to_dict(comparison)["columns"][0]["range"]
    assert (entry["trim"], entry["lower"], entry["upper"]) == (1, 1.0, 9.0)
    assert entry["reference_max"] == 1e6 and entry["above"] == 5
    back = _read_back(comparison, bins=True)
    assert back.columns[0].value_range == comparison.columns[0].value_range
    assert back.thresholds.range_trim == 1
    assert to_html(back) == to_html(comparison)


def test_reports_without_a_trim_read_back_with_the_extremes_as_bounds() -> None:
    ref = pd.DataFrame({"x": np.tile([2.0, 0.0, 49.0, 7.0, 7.0], 10)})
    data = to_dict(compare(ref, ref.assign(x=ref.x + 0.5)))
    for key in ("trim", "lower", "upper"):
        del data["columns"][0]["range"][key]
    del data["thresholds"]["range_trim"]
    back = comparison_from_dict(json.loads(json.dumps(data)))
    r = back.columns[0].value_range
    assert r is not None and r.trim == 0
    assert (r.lower, r.upper) == (0.0, 49.0)
    assert back.thresholds.range_trim == 0


def test_read_back_keeps_the_category_counts() -> None:
    ref = pd.DataFrame({"city": ["a", "b"] * 50})
    cur = pd.DataFrame({"city": [f"c{i}" for i in range(30)] + ["a"] * 70})
    back = _read_back(compare(ref, cur), max_values=5)
    card = back.columns[0].cardinality
    assert card is not None
    assert len(card.new) == 5 and card.n_new == 30 and card.n_vanished == 1
    assert "and 25 more" in to_html(back)
    assert "and 10 more" in to_html(compare(ref, cur))


def test_read_back_range_counts_non_missing_values() -> None:
    ref = pd.DataFrame({"x": [1.0, 2.0, np.nan, 3.0] * 10})
    cur = pd.DataFrame({"x": [1.0, 20.0, np.nan, np.nan] * 10})
    original = compare(ref, cur).columns[0].value_range
    back = _read_back(compare(ref, cur)).columns[0].value_range
    assert back == original


def test_read_back_multivariate() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(3)
    ref = customers(rng, 2_000, 0, "2026-10-01")
    cur = customers(rng, 2_000, 2_000, "2026-11-01")
    comparison = compare(ref, cur, multivariate=True)
    back = _read_back(comparison, bins=True)
    assert back.multivariate == comparison.multivariate
    assert to_html(back) == to_html(comparison)


def test_read_back_rejects_other_reports() -> None:
    rng = np.random.default_rng(2)
    ref = customers(rng, 300, 0, "2026-10-01")
    cur = customers(rng, 600, 300, "2026-11-01")
    by_period = periods_to_dict(compare_periods(ref, cur, time_column="signup_at", freq="W"))
    with pytest.raises(ValueError, match="report by period"):
        comparison_from_dict(by_period)
    report = to_dict(compare(ref, cur))
    with pytest.raises(ValueError, match="schema_version 99"):
        comparison_from_dict({**report, "schema_version": 99})


# ---------------------------------------------------- reading back by period


@pytest.fixture(scope="module")
def weekly_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A reference month and two current months, drifted in the second, with
    a week without data, a short week and rows without a timestamp."""
    rng = np.random.default_rng(7)
    ref = customers(rng, 2_000, 0, "2026-10-01")
    cur = pd.concat(
        [customers(rng, 2_000, 2_000, "2026-11-01"), drifted(rng, 2_000, 4_000, "2026-12-01")],
        ignore_index=True,
    )
    t = cur["signup_at"]
    gap = (t >= "2026-11-09") & (t < "2026-11-16")
    short = (t >= "2026-11-16") & (t < "2026-11-23")
    cur = cur[~gap & ~(short & (rng.random(len(cur)) < 0.9))].reset_index(drop=True)
    cur.loc[:4, "signup_at"] = pd.NaT
    return ref, cur


def _periods_back(result: PeriodComparison, **kwargs: object) -> PeriodComparison:
    return periods_from_dict(json.loads(periods_to_json(result, **kwargs)))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "against",
    [{"against": "reference"}, {"against": "previous"}, {"against": "season", "season": 2}],
    ids=["reference", "previous", "season"],
)
def test_read_back_periods_render_like_the_comparison(
    weekly_tables: tuple[pd.DataFrame, pd.DataFrame], against: dict[str, object]
) -> None:
    ref, cur = weekly_tables
    res = compare_periods(ref, cur, time_column="signup_at", freq="W", min_rows=50, **against)
    back = _periods_back(res, bins=True)
    assert back.status is res.status
    assert [p.period for p in back.periods] == [p.period for p in res.periods]
    assert [p.baseline for p in back.periods] == [p.baseline for p in res.periods]
    assert periods_to_text(back, verbose=True) == periods_to_text(res, verbose=True)
    assert periods_to_markdown(back) == periods_to_markdown(res)
    assert periods_to_html(back) == periods_to_html(res)
    assert periods_to_dict(back, bins=True) == periods_to_dict(res, bins=True)


def test_read_back_periods_keep_gaps_and_short_periods(
    weekly_tables: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    ref, cur = weekly_tables
    res = compare_periods(ref, cur, time_column="signup_at", freq="W", min_rows=50)
    back = _periods_back(res)
    skipped = [(p.label, p.n_rows) for p in back.periods if p.comparison is None]
    assert skipped == [(p.label, p.n_rows) for p in res.periods if p.comparison is None]
    assert any(n == 0 for _, n in skipped) and any(n > 0 for _, n in skipped)
    assert back.missing_time == res.missing_time == 5
    assert back.n_reference == 2_000
    onset = back.onset("age")
    assert onset is not None and onset.label == "2026-11-30/2026-12-06"


@pytest.mark.parametrize("freq", ["D", "M", "Q"])
def test_read_back_periods_of_other_frequencies(
    weekly_tables: tuple[pd.DataFrame, pd.DataFrame], freq: str
) -> None:
    ref, cur = weekly_tables
    res = compare_periods(ref, cur, time_column="signup_at", freq=freq, min_rows=20)
    back = _periods_back(res)
    assert [p.label for p in back.periods] == [p.label for p in res.periods]
    assert [p.end for p in back.periods] == [p.end for p in res.periods]


def test_read_back_periods_rejects_other_reports(
    weekly_tables: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    ref, cur = weekly_tables
    with pytest.raises(ValueError, match="single comparison"):
        periods_from_dict(to_dict(compare(ref, cur)))
    report = periods_to_dict(compare_periods(ref, cur, time_column="signup_at", freq="W"))
    with pytest.raises(ValueError, match="schema_version 2"):
        periods_from_dict({**report, "schema_version": 2})
    with pytest.raises(ValueError, match="read it with periods_from_dict"):
        comparison_from_dict(report)


def test_read_back_periods_rejects_a_label_that_is_not_its_period(
    weekly_tables: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    ref, cur = weekly_tables
    report = periods_to_dict(compare_periods(ref, cur, time_column="signup_at", freq="W"))
    # a report written by week, with the frequency edited to month
    with pytest.raises(ValueError, match="which is period '2026-10' of 'M'"):
        periods_from_dict({**report, "freq": "M"})
    with pytest.raises(ValueError, match="invalid frequency 'fortnight'"):
        periods_from_dict({**report, "freq": "fortnight"})


def test_read_back_weighted_grading() -> None:
    rng = np.random.default_rng(4)
    ref = customers(rng, 2_000, 0, "2026-10-01")
    cur = drifted(rng, 2_000, 2_000, "2026-11-01").assign(legacy_flag=False)
    weights = {"age": 0.0, "plan": 0.0, "discount": 0.0, "device": 0.0}
    comparison = compare(ref, cur, weights=weights)
    data = to_dict(comparison)
    assert data["grading"] == "weighted"
    assert {c["column"]: c["weight"] for c in data["columns"]}["age"] == 0.0
    back = _read_back(comparison, bins=True)
    assert back.weighted
    assert back.status is comparison.status
    assert back.weighted_share() == comparison.weighted_share()
    assert to_dict(back, bins=True) == to_dict(comparison, bins=True)


def test_reports_without_a_grading_key_read_back_as_worst_of(
    drifted_comparison: Comparison,
) -> None:
    data = to_dict(drifted_comparison)
    assert data["grading"] == "worst"
    del data["grading"]
    for c in data["columns"]:
        del c["weight"]
    back = comparison_from_dict(data)
    assert not back.weighted and back.status is drifted_comparison.status
