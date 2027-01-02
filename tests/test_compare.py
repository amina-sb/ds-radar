import numpy as np
import pandas as pd
import pytest

from ds_radar.binning import ColumnKind
from ds_radar.compare import Status, Thresholds, compare, worst
from ds_radar.metrics import chi_square_test, psi
from ds_radar.report import to_dict


def _frame(rng: np.random.Generator, n: int, shift: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": rng.normal(40 + shift, 10, n),
            "plan": rng.choice(["free", "pro", "team"], n, p=[0.7, 0.25, 0.05]),
        }
    )


def test_identical_distributions_are_ok() -> None:
    rng = np.random.default_rng(0)
    res = compare(_frame(rng, 5_000), _frame(rng, 5_000))
    assert res.status is Status.OK
    assert res.flagged() == []
    assert [f.check for f in res.column("age").findings] == ["missing", "psi", "ks", "out_of_range"]
    assert [f.check for f in res.column("plan").findings] == ["missing", "psi", "new_categories"]


def test_bins_kept_on_the_report_match_the_standalone_metrics() -> None:
    rng = np.random.default_rng(11)
    ref, cur = _frame(rng, 2_000), _frame(rng, 2_000, shift=3.0)
    res = compare(ref, cur, thresholds=Thresholds(n_bins=8))
    for name, kind in (("age", ColumnKind.NUMERIC), ("plan", ColumnKind.CATEGORICAL)):
        c = res.column(name)
        assert c.bins is not None and c.bins.kind is kind
        assert c.bins.n_reference == 2_000 and c.bins.n_current == 2_000
        assert c.drift["psi"] == psi(ref[name], cur[name], n_bins=8)
        assert c.drift["chi_square"] == chi_square_test(ref[name], cur[name], n_bins=8)
    age_bins = res.column("age").bins
    assert age_bins is not None and len(age_bins.labels) == 8


def test_mean_shift_is_drift_on_psi_and_ks() -> None:
    rng = np.random.default_rng(1)
    res = compare(_frame(rng, 5_000), _frame(rng, 5_000, shift=6.0))  # 0.6 sd
    age = res.column("age")
    assert age.status is Status.DRIFT
    statuses = {f.check: f.status for f in age.findings}
    assert statuses["psi"] is Status.DRIFT and statuses["ks"] is Status.DRIFT
    assert res.flagged() == ["age"]
    assert res.status is Status.DRIFT


def test_small_snapshots_do_not_raise_false_alarms() -> None:
    # with 100 rows per snapshot the null expectation of PSI is 9 * (2 / 100) = 0.18,
    # above the warn level, so ungated PSI would warn on most identical columns
    rng = np.random.default_rng(2)
    flagged = 0
    for _ in range(50):
        res = compare(_frame(rng, 100), _frame(rng, 100))
        flagged += res.column("age").status is not Status.OK
    assert flagged <= 3


def test_gating_can_be_switched_off_with_alpha_close_to_one() -> None:
    rng = np.random.default_rng(3)
    ref, cur = _frame(rng, 100), _frame(rng, 100, shift=1.5)
    loose = compare(ref, cur, thresholds=Thresholds(alpha=0.999_999))
    strict = compare(ref, cur)
    assert loose.column("age").drift["psi"].statistic > 0.1
    assert loose.column("age").status.rank >= strict.column("age").status.rank


def test_new_category_and_missing_spike() -> None:
    rng = np.random.default_rng(4)
    ref = _frame(rng, 5_000)
    cur = _frame(rng, 5_000)
    cur.loc[:399, "plan"] = "trial"  # 8% of rows in a category never seen before
    cur.loc[1000:1299, "age"] = np.nan  # 6 percentage points more missing
    res = compare(ref, cur)
    plan = {f.check: f for f in res.column("plan").findings}
    assert plan["new_categories"].status is Status.DRIFT
    assert plan["new_categories"].value == pytest.approx(0.08)
    assert plan["new_categories"].message.startswith("1 new category,")
    assert res.column("plan").cardinality is not None
    assert res.column("plan").cardinality.new == ["trial"]  # type: ignore[union-attr]
    age = {f.check: f for f in res.column("age").findings}
    assert age["missing"].status is Status.WARN
    assert age["missing"].value == pytest.approx(0.06)


def test_column_that_became_constant() -> None:
    rng = np.random.default_rng(5)
    ref, cur = _frame(rng, 1_000), _frame(rng, 1_000)
    cur["plan"] = "free"
    report = compare(ref, cur).column("plan")
    assert report.status is Status.DRIFT
    assert "constant" in [f.check for f in report.findings]


def test_category_dtype_column_that_became_constant() -> None:
    dtype = pd.CategoricalDtype(["a", "b", "c"])
    ref = pd.DataFrame({"x": pd.Series(["a", "b", "c"] * 100, dtype=dtype)})
    cur = pd.DataFrame({"x": pd.Series(["a"] * 300, dtype=dtype)})
    report = compare(ref, cur).column("x")
    assert "constant" in [f.check for f in report.findings]
    assert report.cardinality is not None
    assert report.cardinality.vanished == ["b", "c"]


def test_all_missing_column_is_reported_without_drift_metrics() -> None:
    rng = np.random.default_rng(6)
    ref, cur = _frame(rng, 1_000), _frame(rng, 1_000)
    cur["age"] = np.nan
    report = compare(ref, cur).column("age")
    assert report.drift == {} and report.bins is None
    assert {f.check: f.status for f in report.findings} == {
        "missing": Status.DRIFT,
        "constant": Status.DRIFT,
    }


def test_schema_changes_are_table_findings() -> None:
    rng = np.random.default_rng(7)
    ref = _frame(rng, 500).assign(score=1.0, zip=10_001)
    cur = _frame(rng, 500).assign(region="east", zip="10001")
    res = compare(ref, cur)
    table = {f.check: f.status for f in res.table_findings}
    assert table["removed_column"] is Status.DRIFT
    assert table["added_column"] is Status.WARN
    assert table["dtype_change"] is Status.DRIFT
    assert res.column("zip").drift == {}  # numeric -> string: not comparable
    assert res.status is Status.DRIFT


def test_duplicate_spike_is_a_table_finding() -> None:
    rng = np.random.default_rng(8)
    ref = _frame(rng, 2_000)
    cur = _frame(rng, 2_000)
    cur = pd.concat([cur, cur.head(100)], ignore_index=True)
    dup = next(f for f in compare(ref, cur).table_findings if f.check == "duplicates")
    assert dup.status is Status.DRIFT
    assert dup.value == pytest.approx(100 / 2_100)


def test_double_load_is_found_in_a_table_with_an_identifier() -> None:
    rng = np.random.default_rng(9)
    ref, cur = _frame(rng, 2_000), _frame(rng, 2_000)
    ref["event_id"] = [f"ev_{i}" for i in range(2_000)]
    cur["event_id"] = [f"ev_{i}" for i in range(2_000, 4_000)]
    res = compare(ref, cur)
    assert res.duplicates.duplicates_current == 0
    cur = pd.concat([cur, cur.head(50)], ignore_index=True)
    res = compare(ref, cur)
    assert (res.duplicates.duplicates_reference, res.duplicates.duplicates_current) == (0, 50)


def test_integer_column_that_gained_missing_values_is_still_compared() -> None:
    ref = pd.DataFrame({"n": np.arange(1_000) % 7})
    cur = pd.DataFrame({"n": np.where(np.arange(1_000) < 950, np.arange(1_000) % 7, np.nan)})
    res = compare(ref, cur)
    assert {f.check: f.status for f in res.table_findings}["dtype_change"] is Status.WARN
    assert "psi" in res.column("n").drift


def test_thresholds_are_validated() -> None:
    with pytest.raises(ValueError, match="psi_warn"):
        Thresholds(psi_warn=0.3, psi_drift=0.2)
    with pytest.raises(ValueError, match="alpha"):
        Thresholds(alpha=0.0)
    # an AUC below 0.5 is a classifier worse than chance, not a level of drift
    with pytest.raises(ValueError, match="auc_warn"):
        Thresholds(auc_warn=0.4)
    with pytest.raises(ValueError, match="auc_warn"):
        Thresholds(auc_warn=0.7, auc_drift=0.6)


def test_worst_status() -> None:
    assert worst([]) is Status.OK
    assert worst([Status.WARN, Status.OK]) is Status.WARN
    assert worst([Status.WARN, Status.DRIFT, Status.OK]) is Status.DRIFT


def _orders(start: str, first_id: int, n: int, rng: np.random.Generator) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": [f"ord-{first_id + i:07d}" for i in range(n)],
            "created_at": pd.date_range(start, periods=n, freq="min"),
            "amount": rng.lognormal(3, 1, n),
        }
    )


def test_identifier_and_timestamp_columns_skip_distribution_checks() -> None:
    rng = np.random.default_rng(9)
    res = compare(_orders("2026-01-01", 0, 3_000, rng), _orders("2026-02-01", 3_000, 3_000, rng))
    assert res.status is Status.OK
    order_id, created_at = res.column("order_id"), res.column("created_at")
    assert order_id.skipped is not None and order_id.skipped.startswith("identifier-like")
    assert created_at.skipped == "datetime column"
    assert order_id.drift == {} and created_at.drift == {}
    assert order_id.bins is None and created_at.bins is None
    assert res.column("amount").skipped is None


def test_skipped_columns_still_get_quality_checks() -> None:
    rng = np.random.default_rng(10)
    ref = _orders("2026-01-01", 0, 1_000, rng)
    cur = _orders("2026-02-01", 1_000, 1_000, rng)
    cur["order_id"] = "ord-0000000"  # a default filled in upstream
    cur.loc[:199, "created_at"] = pd.NaT
    res = compare(ref, cur)
    assert "constant" in [f.check for f in res.column("order_id").findings]
    assert res.column("created_at").status is Status.DRIFT


def test_small_categorical_column_is_not_mistaken_for_an_identifier() -> None:
    ref = pd.DataFrame({"city": [f"c{i}" for i in range(30)]})
    assert compare(ref, ref).column("city").skipped is None


def test_auto_increment_key_is_skipped_like_a_string_identifier() -> None:
    rng = np.random.default_rng(15)
    ref = pd.DataFrame({"order_id": np.arange(1, 2_001), "amount": rng.gamma(2.0, 30.0, 2_000)})
    cur = pd.DataFrame({"order_id": np.arange(2_001, 4_001), "amount": rng.gamma(2.0, 30.0, 2_000)})
    res = compare(ref, cur)
    key = res.column("order_id")
    assert key.skipped == "identifier-like: distinct integers in row order"
    assert key.drift == {} and key.value_range is None
    assert res.status is Status.OK

    shuffled = compare(ref.sample(frac=1.0, random_state=0), cur).column("order_id")
    assert shuffled.skipped == "identifier-like: distinct integers filling 100% of their range"


def test_integer_key_with_missing_values_read_as_float_is_skipped() -> None:
    ids = np.arange(500, dtype=float)
    ids[::25] = np.nan  # how a CSV reader stores an integer column with gaps
    ref = pd.DataFrame({"id": ids})
    cur = pd.DataFrame({"id": ids + 500})
    assert compare(ref, cur).column("id").skipped == (
        "identifier-like: distinct integers in row order"
    )


def test_integer_features_are_not_mistaken_for_identifiers() -> None:
    rng = np.random.default_rng(16)
    # all distinct, but neither sorted nor dense
    amount = rng.choice(np.arange(1_000, 500_000), size=300, replace=False)
    n_orders = rng.poisson(3.2, 2_000)  # repeated values
    short = np.arange(30)  # sorted and distinct, but too few values
    for values in (amount, n_orders, short):
        df = pd.DataFrame({"x": values})
        assert compare(df, df).column("x").skipped is None


def test_explicit_numeric_kind_turns_off_identifier_detection() -> None:
    ref = pd.DataFrame({"rank": np.arange(1_000)})
    assert compare(ref, ref).column("rank").skipped is not None
    forced = compare(ref, ref, kinds={"rank": "numeric"}).column("rank")
    assert forced.skipped is None and "ks" in forced.drift


def test_skipped_integer_key_still_gets_quality_checks() -> None:
    ref = pd.DataFrame({"id": np.arange(1_000)})
    cur = pd.DataFrame({"id": np.zeros(1_000, dtype=int)})  # a default filled in upstream
    c = compare(ref, cur).column("id")
    assert c.skipped is not None
    assert c.status is Status.DRIFT
    assert {f.check for f in c.findings} == {"missing", "constant"}


def test_per_column_override_loosens_one_column_only() -> None:
    rng = np.random.default_rng(11)
    ref = _frame(rng, 5_000).assign(income=rng.normal(50, 10, 5_000))
    cur = _frame(rng, 5_000, shift=6.0).assign(income=rng.normal(56, 10, 5_000))
    res = compare(ref, cur, overrides={"age": {"psi_drift": 1.0, "ks_drift": 1.0}})
    assert res.column("age").status is Status.WARN
    assert res.column("income").status is Status.DRIFT


def test_override_with_a_full_thresholds_object() -> None:
    rng = np.random.default_rng(12)
    ref, cur = _frame(rng, 2_000), _frame(rng, 2_000)
    cur.loc[:99, "age"] = np.nan  # +5 points missing
    res = compare(ref, cur, overrides={"age": Thresholds(missing_warn=0.5, missing_drift=0.6)})
    assert res.column("age").status is Status.OK


def test_forced_categorical_kind_for_a_code_column() -> None:
    rng = np.random.default_rng(13)
    ref = pd.DataFrame({"code": rng.choice([10, 20, 30], 3_000, p=[0.6, 0.3, 0.1])})
    cur = pd.DataFrame({"code": rng.choice([10, 20, 30, 40], 3_000, p=[0.5, 0.3, 0.1, 0.1])})
    res = compare(ref, cur, kinds={"code": "categorical"})
    report = res.column("code")
    assert report.kind.value == "categorical"
    assert "ks" not in report.drift
    assert report.cardinality is not None and report.cardinality.new == [40]


def test_ignored_columns_are_dropped_from_every_check() -> None:
    rng = np.random.default_rng(14)
    ref = _frame(rng, 1_000).assign(batch=1, loaded_at=range(1_000))
    cur = _frame(rng, 1_000)
    cur = pd.concat([cur, cur.head(50)], ignore_index=True).assign(loaded_at=range(1_050))
    noisy = compare(ref, cur)
    assert noisy.duplicates.duplicates_current == 0  # loaded_at makes every row unique
    assert noisy.schema.removed == ["batch"]
    res = compare(ref, cur, ignore=["batch", "loaded_at"])
    assert res.ignored == ["batch", "loaded_at"]
    assert res.schema.unchanged
    assert res.duplicates.duplicates_current == 50
    assert [c.column for c in res.columns] == ["age", "plan"]


def test_unread_ignored_columns_give_the_same_comparison() -> None:
    rng = np.random.default_rng(14)
    ref = _frame(rng, 1_000).assign(batch=1, loaded_at=range(1_000))
    cur = _frame(rng, 1_000).assign(loaded_at=range(1_000))
    ignore = ["batch", "loaded_at"]
    header = [*ref.columns]
    loaded = compare(ref, cur, ignore=ignore, weights={"age": 2.0})
    unread = compare(
        ref.drop(columns=ignore),
        cur.drop(columns="loaded_at"),
        ignore=ignore,
        weights={"age": 2.0},
        header=header,
    )
    assert to_dict(unread, bins=True) == to_dict(loaded, bins=True)
    assert unread.ignored == ignore


def test_header_checks_names_and_unread_columns() -> None:
    df = pd.DataFrame({"a": [1.0, 2.0], "k": [1, 2]})
    header = ["a", "k", "blob"]
    with pytest.raises(ValueError, match="neither snapshot"):
        compare(df, df, ignore=["blob", "bolb"], header=header)
    # an unread ignored column is still known, so the conflicts are reported as such
    with pytest.raises(ValueError, match="cannot have a weight"):
        compare(df, df, ignore=["blob"], weights={"blob": 1.0}, header=header)
    with pytest.raises(ValueError, match="cannot also be ignored"):
        compare(df, df, ignore=["blob"], keys=["blob"], header=header)
    with pytest.raises(ValueError, match=r"\['blob'\] in the header were not read"):
        compare(df, df, header=header)
    with pytest.raises(ValueError, match=r"does not list column\(s\) \['k'\]"):
        compare(df, df, header=["a"])


def test_key_columns_for_duplicates() -> None:
    ref = pd.DataFrame({"id": range(500), "v": np.arange(500.0)})
    cur = ref.copy()
    cur.loc[:19, "id"] = 499  # 20 rows share one id
    assert compare(ref, cur).duplicates.duplicates_current == 0
    dup = compare(ref, cur, keys=["id"]).duplicates
    assert dup.columns == ["id"] and dup.duplicates_current == 20


def test_configuration_typos_raise() -> None:
    df = pd.DataFrame({"a": [1.0, 2.0]})
    with pytest.raises(ValueError, match="neither snapshot"):
        compare(df, df, ignore=["b"])
    with pytest.raises(ValueError, match="neither snapshot"):
        compare(df, df, overrides={"b": {"psi_warn": 0.2}})
    with pytest.raises(ValueError, match="unknown threshold"):
        compare(df, df, overrides={"a": {"psi_wran": 0.2}})
    with pytest.raises(ValueError, match="neither snapshot"):
        compare(df, df, kinds={"b": "numeric"})
    with pytest.raises(ValueError, match="cannot also be ignored"):
        compare(df.assign(k=1), df.assign(k=1), keys=["k"], ignore=["k"])


def test_unit_error_in_a_few_rows_is_graded_by_the_range_check() -> None:
    rng = np.random.default_rng(21)
    ref = pd.DataFrame({"income": rng.lognormal(11.0, 0.5, 4_000)})
    cur = pd.DataFrame({"income": rng.lognormal(11.0, 0.5, 4_000)})
    cur.loc[:239, "income"] /= 1_000  # 6% of rows in thousands
    c = compare(ref, cur).column("income")
    status = {f.check: f.status for f in c.findings}
    assert status["psi"] is Status.OK and status["ks"] is Status.OK
    assert status["out_of_range"] is Status.DRIFT
    assert c.value_range is not None and c.value_range.below >= 240
    assert c.cardinality is None
    message = next(f.message for f in c.findings if f.check == "out_of_range")
    assert message.startswith("6.0% below and <0.1% above the reference range")

    relaxed = compare(ref, cur, overrides={"income": {"out_of_range_drift": 0.1}})
    assert relaxed.column("income").status is Status.WARN


def test_range_trim_looks_past_stray_reference_values() -> None:
    rng = np.random.default_rng(23)
    ref = pd.DataFrame({"latency_ms": rng.gamma(4.0, 20.0, 3_000)})
    ref.loc[0, "latency_ms"] = 9e6  # one request that hung in the reference
    cur = pd.DataFrame({"latency_ms": rng.gamma(4.0, 20.0, 3_000)})
    cur.loc[:149, "latency_ms"] *= 1_000  # 5% of rows in microseconds
    plain = compare(ref, cur).column("latency_ms")
    assert {f.check: f.status for f in plain.findings}["out_of_range"] is Status.OK

    for trimmed in (
        compare(ref, cur, thresholds=Thresholds(range_trim=1)),
        compare(ref, cur, overrides={"latency_ms": {"range_trim": 1}}),
    ):
        c = trimmed.column("latency_ms")
        assert c.value_range is not None and c.value_range.trim == 1
        assert c.value_range.above >= 150
        finding = next(f for f in c.findings if f.check == "out_of_range")
        assert finding.status is Status.DRIFT
        assert "the reference range without its 1 most extreme values at each end" in (
            finding.message
        )


@pytest.mark.parametrize("trim", [-1, 1.5, True])
def test_range_trim_must_be_a_non_negative_integer(trim: object) -> None:
    with pytest.raises(ValueError, match="range_trim"):
        Thresholds(range_trim=trim)  # type: ignore[arg-type]


def test_range_check_needs_significance_on_small_snapshots() -> None:
    ref = pd.DataFrame({"x": np.arange(20, dtype=float)})
    cur = pd.DataFrame({"x": np.r_[np.arange(1, 20, dtype=float), 25.0]})
    c = compare(ref, cur).column("x")
    finding = next(f for f in c.findings if f.check == "out_of_range")
    assert finding.value == pytest.approx(0.05)
    assert finding.status is Status.OK  # one new maximum in 20 draws is not evidence


def test_categorical_columns_have_no_range_check() -> None:
    rng = np.random.default_rng(2)
    c = compare(_frame(rng, 500), _frame(rng, 500)).column("plan")
    assert c.value_range is None
    assert "out_of_range" not in {f.check for f in c.findings}


# ------------------------------------------------------------- weighted grading


def _shifted_table(rng: np.random.Generator, n: int = 3_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Four independent columns; only ``a`` moves (1 sd), ``b`` moves a little."""
    ref = pd.DataFrame({c: rng.normal(0, 1, n) for c in "abcd"})
    cur = pd.DataFrame({c: rng.normal(0, 1, n) for c in "abcd"})
    cur["a"] += 1.0
    cur["b"] += 0.4
    return ref, cur


def test_without_weights_the_grading_is_worst_of() -> None:
    ref, cur = _shifted_table(np.random.default_rng(20))
    res = compare(ref, cur)
    assert not res.weighted
    assert all(c.weight is None for c in res.columns)
    assert "weighted_drift" not in [f.check for f in res.table_findings]
    assert np.isnan(res.weighted_share())
    assert res.status is Status.DRIFT


def test_drifting_column_without_weight_does_not_gate() -> None:
    ref, cur = _shifted_table(np.random.default_rng(21))
    res = compare(ref, cur, weights={"a": 0.0, "b": 0.0})
    assert res.weighted
    assert res.column("a").status is Status.DRIFT  # still reported
    assert res.weighted_share() == 0.0
    assert res.status is Status.OK


def test_drifting_column_with_most_of_the_weight_gates() -> None:
    ref, cur = _shifted_table(np.random.default_rng(22))
    res = compare(ref, cur, weights={"a": 0.6, "b": 0.0, "c": 0.2, "d": 0.2})
    finding = res.table_findings[-1]
    assert finding.check == "weighted_drift"
    assert finding.value == pytest.approx(0.6)
    assert finding.status is Status.DRIFT
    assert res.status is Status.DRIFT


def test_flagged_share_grades_warn() -> None:
    ref, cur = _shifted_table(np.random.default_rng(23))
    assert compare(ref, cur).column("b").status is Status.WARN
    # b is flagged but not drifted: 0.3 of the weight flagged, none drifted
    res = compare(ref, cur, weights={"a": 0.0, "b": 0.3, "c": 0.35, "d": 0.35})
    assert res.weighted_share(Status.DRIFT) == 0.0
    assert res.weighted_share(Status.WARN) == pytest.approx(0.3)
    assert res.status is Status.WARN
    # a small drifted share below weighted_drift is a warning too
    res = compare(ref, cur, weights={"a": 0.15, "b": 0.0, "c": 0.45, "d": 0.4})
    assert res.weighted_share() == pytest.approx(0.15)
    assert res.status is Status.WARN


def test_empty_weights_grade_the_share_of_drifted_columns() -> None:
    ref, cur = _shifted_table(np.random.default_rng(24))
    res = compare(ref, cur, weights={})
    assert [c.weight for c in res.columns] == [1.0] * 4
    assert res.weighted_share() == pytest.approx(0.25)
    assert res.status is Status.DRIFT
    loose = compare(ref, cur, weights={}, thresholds=Thresholds(weighted_drift=0.5))
    assert loose.status is Status.WARN


def test_default_weight_zero_counts_only_named_columns() -> None:
    ref, cur = _shifted_table(np.random.default_rng(25))
    res = compare(ref, cur, weights={"c": 1.0}, default_weight=0.0)
    assert {c.column: c.weight for c in res.columns} == {"a": 0.0, "b": 0.0, "c": 1.0, "d": 0.0}
    assert res.status is Status.OK


def test_all_zero_weights_leave_only_the_table_findings() -> None:
    ref, cur = _shifted_table(np.random.default_rng(26))
    res = compare(ref, cur, weights={}, default_weight=0.0)
    finding = res.table_findings[-1]
    assert finding.status is Status.OK and finding.value is None
    assert "no compared column" in finding.message
    assert np.isnan(res.weighted_share())


def test_schema_findings_still_gate_a_weighted_comparison() -> None:
    ref, cur = _shifted_table(np.random.default_rng(27))
    res = compare(ref, cur.drop(columns="d"), weights={"d": 5.0}, default_weight=0.0)
    assert {f.check: f.status for f in res.table_findings}["removed_column"] is Status.DRIFT
    assert np.isnan(res.weighted_share())  # no compared column has weight
    assert res.status is Status.DRIFT


def test_weights_are_validated() -> None:
    ref, cur = _shifted_table(np.random.default_rng(28), n=200)
    with pytest.raises(ValueError, match="in neither snapshot"):
        compare(ref, cur, weights={"e": 1.0})
    with pytest.raises(ValueError, match=r"\['a', 'b'\]"):
        compare(ref, cur, weights={"a": -1.0, "b": float("nan")})
    with pytest.raises(ValueError, match="default_weight"):
        compare(ref, cur, weights={}, default_weight=float("inf"))
    with pytest.raises(ValueError, match="ignored column"):
        compare(ref, cur, weights={"a": 1.0}, ignore=["a"])
    with pytest.raises(ValueError, match="weighted_warn"):
        Thresholds(weighted_warn=0.3, weighted_drift=0.2)
    with pytest.raises(ValueError, match="weighted_drift <= 1"):
        Thresholds(weighted_drift=1.5)


def test_weighted_share_does_not_depend_on_the_summation_order() -> None:
    # added left to right, 0.3 + 0.4 + 0.2 + 0.1 is 0.9999999999999999, which
    # made the share 0.30000000000000004 on Python 3.10 and 3.11
    ref, cur = _shifted_table(np.random.default_rng(29))
    res = compare(ref, cur, weights={"a": 0.3, "b": 0.4, "c": 0.2, "d": 0.1})
    assert res.weighted_share() == 0.3
    assert res.table_findings[-1].value == 0.3
