import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synthetic import customers, drifted

from ds_radar import Change, Status, compare, diff_reports, read_report
from ds_radar.report import SCHEMA_VERSION, to_dict, to_json


def _report(
    table: list[dict[str, Any]] | None = None,
    columns: dict[str, list[tuple[str, str]]] | None = None,
) -> dict[str, Any]:
    """A minimal report: table findings as given, column findings as (check, status)."""
    cols = [
        {
            "column": name,
            "findings": [
                {"check": check, "status": status, "message": f"{check} {status}", "value": None}
                for check, status in findings
            ],
        }
        for name, findings in (columns or {}).items()
    ]
    statuses = [Status(f["status"]) for f in table or []]
    statuses += [Status(f["status"]) for c in cols for f in c["findings"]]
    return {
        "schema_version": SCHEMA_VERSION,
        "status": max(statuses, key=lambda s: s.rank, default=Status.OK).value,
        "table_findings": table or [],
        "columns": cols,
    }


def _kinds(diff: Any) -> dict[tuple[str | None, str], Change]:
    return {(c.column, c.check): c.change for c in diff.changes}


def test_every_kind_of_change() -> None:
    before = _report(
        columns={
            "a": [("missing", "ok"), ("psi", "warn")],
            "b": [("missing", "drift"), ("psi", "warn")],
            "c": [("missing", "drift")],
            "gone": [("psi", "drift")],
        }
    )
    after = _report(
        columns={
            "a": [("missing", "warn"), ("psi", "drift")],
            "b": [("missing", "warn"), ("psi", "warn")],
            "c": [("missing", "ok")],
            "added": [("psi", "warn"), ("missing", "ok")],
        }
    )
    diff = diff_reports(before, after)
    assert _kinds(diff) == {
        ("a", "missing"): Change.NEW,
        ("a", "psi"): Change.WORSE,
        ("b", "missing"): Change.BETTER,
        ("b", "psi"): Change.UNCHANGED,
        ("c", "missing"): Change.RESOLVED,
        ("added", "psi"): Change.NEW,
        ("gone", "psi"): Change.RESOLVED,
    }
    gone = diff.of(Change.RESOLVED)[-1]
    assert (gone.before, gone.after, gone.message) == (Status.DRIFT, None, "psi drift")
    assert [(c.column, c.check) for c in diff.regressions] == [
        ("a", "missing"),
        ("a", "psi"),
        ("added", "psi"),
    ]
    assert diff.regression_status() is Status.DRIFT
    assert (diff.status_before, diff.status_after) == (Status.DRIFT, Status.DRIFT)


def test_identical_reports_have_no_regressions() -> None:
    report = _report(columns={"a": [("psi", "drift"), ("ks", "ok")]})
    diff = diff_reports(report, copy.deepcopy(report))
    assert [c.change for c in diff.changes] == [Change.UNCHANGED]
    assert diff.regressions == []
    assert diff.regression_status() is Status.OK


def test_weighted_report_regresses_only_through_table_findings() -> None:
    def weighted(share_status: str, psi_status: str) -> dict[str, Any]:
        table = [{"check": "weighted_drift", "status": share_status, "message": "share"}]
        report = _report(table, {"a": [("psi", psi_status)]})
        return {**report, "grading": "weighted", "status": share_status}

    # a column with little weight starts to drift: listed, but not a regression of the gate
    diff = diff_reports(weighted("ok", "ok"), weighted("ok", "drift"))
    assert diff.weighted
    assert [(c.column, c.check, c.table) for c in diff.regressions] == [("a", "psi", False)]
    assert diff.regression_status() is Status.OK
    # enough weight drifts: the weighted finding is new and gates
    diff = diff_reports(weighted("ok", "ok"), weighted("drift", "drift"))
    assert diff.regression_status() is Status.DRIFT
    # the same column regression under worst-of grading gates as before
    diff = diff_reports(
        _report(columns={"a": [("psi", "ok")]}), _report(columns={"a": [("psi", "drift")]})
    )
    assert not diff.weighted and diff.regression_status() is Status.DRIFT


def test_table_findings_are_matched_by_column() -> None:
    def removed(column: str) -> dict[str, Any]:
        return {
            "check": "removed_column",
            "status": "drift",
            "message": f"column {column!r} was removed",
            "value": None,
            "column": column,
        }

    dupes = {"check": "duplicates", "status": "warn", "message": "dupes", "column": None}
    before = _report(table=[removed("x"), dupes])
    after = _report(table=[removed("x"), removed("y"), {**dupes, "status": "drift"}])
    assert _kinds(diff_reports(before, after)) == {
        ("x", "removed_column"): Change.UNCHANGED,
        ("y", "removed_column"): Change.NEW,
        (None, "duplicates"): Change.WORSE,
    }


def test_reports_from_0_1_0_match_schema_findings_by_message() -> None:
    old = {"check": "added_column", "status": "warn", "message": "column 'z' was added"}
    before = _report(table=[old])
    after = _report(table=[{**old, "value": None, "column": "z"}])
    # The previous report cannot say which column it meant, so the two are
    # different findings: one resolved, one new. Never silently merged.
    assert sorted(c.change for c in diff_reports(before, after).changes) == sorted(
        [Change.NEW, Change.RESOLVED]
    )
    assert [c.change for c in diff_reports(before, copy.deepcopy(before)).changes] == [
        Change.UNCHANGED
    ]


def test_schema_version_is_checked() -> None:
    report = _report()
    with pytest.raises(ValueError, match="previous report has schema_version 2"):
        diff_reports({**report, "schema_version": 2}, report)
    with pytest.raises(ValueError, match="current report has schema_version None"):
        diff_reports(report, {k: v for k, v in report.items() if k != "schema_version"})


def test_read_report(tmp_path: Path) -> None:
    good = tmp_path / "report.json"
    good.write_text(json.dumps(_report(columns={"a": [("psi", "warn")]})), encoding="utf-8")
    assert read_report(good)["columns"][0]["column"] == "a"

    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        read_report(bad)
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"rows": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a ds-radar JSON report"):
        read_report(other)


def test_read_report_by_period_on_request(tmp_path: Path) -> None:
    weekly = tmp_path / "weekly.json"
    report = {"schema_version": 1, "mode": "periods", "columns": [], "periods": []}
    weekly.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="is a report by period"):
        read_report(weekly)
    assert read_report(weekly, periods=True) == report
    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text(json.dumps({"schema_version": 1, "mode": "periods"}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a ds-radar JSON report"):
        read_report(incomplete, periods=True)


def test_consecutive_batches_end_to_end(tmp_path: Path) -> None:
    # Batch 1 has the problems of synthetic.drifted. In batch 2 the age shift
    # is fixed, the score shift doubles (warn -> drift), and income arrives in
    # cents instead of dollars. Everything else stays as broken as before.
    rng = np.random.default_rng(0)
    reference = customers(rng, 5_000, 0, "2026-10-01")
    batch1 = drifted(rng, 5_000, 5_000, "2026-11-01")
    batch2 = drifted(rng, 5_000, 10_000, "2026-12-01")
    batch2["age"] = (batch2["age"] - 0.5 * 11).round()
    batch2["score"] += 0.4
    batch2["income"] *= 100

    path = tmp_path / "batch1.json"
    path.write_text(to_json(compare(reference, batch1)), encoding="utf-8")
    diff = diff_reports(read_report(path), to_dict(compare(reference, batch2)))

    kinds = _kinds(diff)
    assert {k for k, v in kinds.items() if v is Change.NEW} == {
        ("income", "psi"),
        ("income", "ks"),
        ("income", "out_of_range"),
    }
    assert {k for k, v in kinds.items() if v is Change.WORSE} == {("score", "psi"), ("score", "ks")}
    assert kinds[("age", "ks")] is Change.RESOLVED
    for unchanged in [
        ("legacy_flag", "removed_column"),
        (None, "duplicates"),
        ("plan", "new_categories"),
        ("discount", "missing"),
        ("device", "constant"),
    ]:
        assert kinds[unchanged] is Change.UNCHANGED, unchanged
    assert diff.regression_status() is Status.DRIFT
