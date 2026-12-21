import json

import numpy as np
import pandas as pd
import pytest
from synthetic import customers, drifted

from ds_radar import Comparison, compare
from ds_radar.report import SCHEMA_VERSION, _scalar, to_dict, to_json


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
