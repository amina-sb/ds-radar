import numpy as np
import pandas as pd
import pytest

from ds_radar import compare
from ds_radar.binning import ColumnKind

pytest.importorskip("sklearn")

from ds_radar.multivariate import (  # noqa: E402
    MAX_CATEGORIES,
    _auc,
    _encode,
    default_columns,
    domain_classifier_test,
)


def _correlated(rng: np.random.Generator, n: int, rho: float) -> pd.DataFrame:
    x = rng.normal(size=n)
    y = rho * x + np.sqrt(1 - rho**2) * rng.normal(size=n)
    return pd.DataFrame({"x": x, "y": y, "noise": rng.normal(size=n)})


def test_auc_matches_pairwise_definition() -> None:
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 5, 60).astype(float)  # many ties
    is_current = rng.random(60) < 0.4
    cur, ref = scores[is_current], scores[~is_current]
    pairs = (cur[:, None] > ref[None, :]) + 0.5 * (cur[:, None] == ref[None, :])
    assert _auc(scores, is_current) == pytest.approx(pairs.mean())


def test_reversed_correlation_is_found_where_univariate_checks_see_nothing() -> None:
    rng = np.random.default_rng(1)
    ref, cur = _correlated(rng, 4_000, 0.8), _correlated(rng, 4_000, -0.8)
    assert compare(ref, cur).status.value == "ok"
    res = domain_classifier_test(ref, cur)
    assert res.auc > 0.8 and res.p_value < 1e-12
    assert res.columns == ["x", "y", "noise"]
    # both halves of the broken pair matter, the unrelated column does not
    assert min(res.importance["x"], res.importance["y"]) > 0.2
    assert abs(res.importance["noise"]) < 0.02


def test_same_distribution_is_not_flagged() -> None:
    rng = np.random.default_rng(2)
    p_values = [
        domain_classifier_test(
            _correlated(rng, 600, 0.5), _correlated(rng, 600, 0.5), n_repeats=1, seed=s
        ).p_value
        for s in range(10)
    ]
    assert min(p_values) > 0.001
    assert np.mean(np.array(p_values) < 0.05) <= 0.3


def test_changed_association_between_categorical_columns() -> None:
    rng = np.random.default_rng(3)
    n = 3_000
    plan = rng.choice(["free", "pro"], n)
    # same marginals; in the current snapshot the plan no longer depends on the device
    device_ref = np.where(rng.random(n) < 0.8, np.where(plan == "pro", "ios", "web"), "android")
    device_cur = rng.permutation(device_ref)
    ref = pd.DataFrame({"plan": plan, "device": device_ref})
    cur = pd.DataFrame({"plan": plan, "device": device_cur})
    res = domain_classifier_test(ref, cur)
    assert res.auc > 0.65 and res.p_value < 1e-6


def test_timestamps_identifiers_and_kind_changes_are_left_out_by_default() -> None:
    rng = np.random.default_rng(4)
    n = 500

    def snapshot(first_id: int, start: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "order_id": np.arange(first_id, first_id + n),
                "sku": [f"sku-{first_id + i}" for i in range(n)],
                "created_at": pd.date_range(start, periods=n, freq="min"),
                "amount": rng.gamma(2.0, 20.0, n),
                "code": rng.integers(0, 5, n),
            }
        )

    ref, cur = snapshot(0, "2026-01-01"), snapshot(n, "2026-02-01")
    cur["code"] = cur["code"].astype(str)
    assert default_columns(ref, cur) == ["amount"]
    res = domain_classifier_test(ref, cur)
    assert res.columns == ["amount"] and res.p_value > 0.001


def test_missing_values_and_infinities_are_encoded() -> None:
    ref = pd.Series([1.0, np.nan, np.inf, -np.inf])
    x, categorical = _encode(ref, pd.Series([2.0]), ColumnKind.NUMERIC)
    assert not categorical
    assert np.isnan(x[1]) and np.isfinite(x[[0, 2, 3, 4]]).all()
    assert x[2] > 1e300 and x[3] < -1e300


def test_rare_categories_are_pooled_and_missing_stays_missing() -> None:
    ref = pd.Series(["a"] * 10 + [f"r{i}" for i in range(200)] + [None])
    x, categorical = _encode(ref, pd.Series(["a", "new"]), ColumnKind.CATEGORICAL)
    assert categorical
    assert np.isnan(x[210])
    codes = x[~np.isnan(x)]
    assert codes.max() == MAX_CATEGORIES - 1 and len(np.unique(codes)) == MAX_CATEGORIES
    assert x[0] == 0.0  # the most frequent category gets the first code


def test_kinds_encode_a_numeric_code_column_as_categories() -> None:
    rng = np.random.default_rng(8)
    n = 2_000
    # region codes whose order means nothing: only codes 1 and 7 swap their
    # share of the second column's high values
    region = rng.choice([1, 4, 7, 9], n)
    ref = pd.DataFrame({"region": region, "v": rng.normal(size=n) + (region == 1)})
    cur = pd.DataFrame({"region": region, "v": rng.normal(size=n) + (region == 7)})
    x, categorical = _encode(ref["region"], cur["region"], ColumnKind.CATEGORICAL)
    assert categorical and set(np.unique(x)) == {0.0, 1.0, 2.0, 3.0}
    res = domain_classifier_test(ref, cur, kinds={"region": "categorical"})
    assert res.p_value < 1e-6 and res.importance["region"] > 0.05


def test_results_are_reproducible_for_a_seed() -> None:
    rng = np.random.default_rng(5)
    ref, cur = _correlated(rng, 800, 0.3), _correlated(rng, 800, 0.0)
    a = domain_classifier_test(ref, cur, seed=7)
    b = domain_classifier_test(ref, cur, seed=7)
    assert a == b


def test_large_snapshots_are_subsampled() -> None:
    rng = np.random.default_rng(6)
    res = domain_classifier_test(
        _correlated(rng, 3_000, 0.5), _correlated(rng, 1_000, 0.5), max_rows=400
    )
    assert res.n_train + res.n_test == 800
    assert res.n_test == 400


def test_invalid_arguments_raise() -> None:
    rng = np.random.default_rng(7)
    df = _correlated(rng, 100, 0.0)
    with pytest.raises(ValueError, match="test_size"):
        domain_classifier_test(df, df, test_size=1.0)
    with pytest.raises(ValueError, match="not in both"):
        domain_classifier_test(df, df.drop(columns="x"), columns=["x"])
    with pytest.raises(ValueError, match="at least 50 rows"):
        domain_classifier_test(df, df.head(10))
    with pytest.raises(ValueError, match="no columns"):
        domain_classifier_test(df[[]], df[[]])


def test_compare_grades_the_classifier_as_a_table_finding() -> None:
    rng = np.random.default_rng(10)
    ref, cur = _correlated(rng, 4_000, 0.8), _correlated(rng, 4_000, -0.8)
    res = compare(ref, cur, multivariate=True)
    finding = res.table_findings[-1]
    assert finding.check == "multivariate" and finding.column is None
    assert finding.status.value == "drift" and res.status.value == "drift"
    assert res.multivariate is not None and finding.value == res.multivariate.auc
    named = finding.message.split("separated most by ")[1]
    assert sorted(named.split(", ")) == ["'x'", "'y'"]
    # the columns themselves are unchanged
    assert res.flagged() == []


def test_compare_without_multivariate_has_no_such_finding() -> None:
    rng = np.random.default_rng(11)
    res = compare(_correlated(rng, 300, 0.8), _correlated(rng, 300, -0.8))
    assert res.multivariate is None
    assert all(f.check != "multivariate" for f in res.table_findings)


def test_compare_multivariate_ok_on_the_same_distribution() -> None:
    rng = np.random.default_rng(12)
    res = compare(_correlated(rng, 1_000, 0.5), _correlated(rng, 1_000, 0.5), multivariate=True)
    finding = res.table_findings[-1]
    assert finding.status.value == "ok"
    assert finding.message.startswith("classifier AUC 0.") and "separated" not in finding.message


def test_compare_multivariate_uses_the_compared_columns_and_kinds() -> None:
    rng = np.random.default_rng(13)
    n = 1_000
    df = pd.DataFrame(
        {
            "order_id": np.arange(n),
            "region": rng.choice([1, 4, 7, 9], n),
            "amount": rng.gamma(2.0, 20.0, n),
            "note": ["x"] * n,
        }
    )
    cur = df.assign(order_id=np.arange(n, 2 * n))
    res = compare(df, cur, kinds={"region": "categorical"}, ignore=["note"], multivariate=True)
    assert res.multivariate is not None
    assert res.multivariate.columns == ["region", "amount"]


def test_compare_multivariate_not_run_on_small_snapshots() -> None:
    rng = np.random.default_rng(14)
    res = compare(_correlated(rng, 30, 0.5), _correlated(rng, 30, 0.5), multivariate=True)
    finding = res.table_findings[-1]
    assert res.multivariate is None
    assert finding.status.value == "ok" and finding.message.startswith("not run: each snapshot")


def test_compare_multivariate_seed_is_reproducible() -> None:
    rng = np.random.default_rng(15)
    ref, cur = _correlated(rng, 600, 0.5), _correlated(rng, 600, 0.2)
    a = compare(ref, cur, multivariate=True, seed=3).multivariate
    b = compare(ref, cur, multivariate=True, seed=3).multivariate
    assert a == b
