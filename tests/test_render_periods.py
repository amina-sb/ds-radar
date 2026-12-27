import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from html_check import assert_self_contained

from ds_radar.compare import Status
from ds_radar.history import read_report
from ds_radar.periods import PeriodComparison, compare_periods
from ds_radar.render_periods import periods_to_html, periods_to_markdown, periods_to_text
from ds_radar.report import periods_to_dict, periods_to_json, to_dict


@pytest.fixture(scope="module")
def tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    reference = pd.DataFrame(
        {"age": rng.normal(40, 10, 4_000), "plan": rng.choice(["free", "pro"], 4_000)}
    )
    days = pd.date_range("2026-11-01", periods=8, freq="D")
    parts = []
    for i, day in enumerate(days):
        if i == 2:
            continue  # a day without data
        n = 40 if i == 4 else 300
        parts.append(
            pd.DataFrame(
                {
                    "age": rng.normal(40 + (12 if i >= 5 else 0), 10, n),
                    "plan": rng.choice(["free", "pro"], n),
                    "created_at": day + pd.to_timedelta(rng.uniform(0, 86_000, n), "s"),
                }
            )
        )
    current = pd.concat(parts, ignore_index=True)
    current.loc[:2, "created_at"] = pd.NaT
    return reference, current


@pytest.fixture(scope="module")
def result(tables: tuple[pd.DataFrame, pd.DataFrame]) -> PeriodComparison:
    return compare_periods(*tables, time_column="created_at")


@pytest.fixture(scope="module")
def previous(tables: tuple[pd.DataFrame, pd.DataFrame]) -> PeriodComparison:
    return compare_periods(*tables, time_column="created_at", against="previous")


def test_text_grid_marks_each_period(result: PeriodComparison) -> None:
    text = periods_to_text(result)
    lines = text.splitlines()
    assert lines[0] == "status: DRIFT (worst period); latest period 2026-11-08: DRIFT"
    assert "8 periods of 'D' by 'created_at', 6 compared; 3 without a timestamp" in lines[1]
    assert lines[2] == "not compared, fewer than 100 rows: 2026-11-03 (0), 2026-11-05 (40)"
    assert lines[4].strip() == "2026-11-01 .. 2026-11-08"
    assert lines[5] == "age  .. . DDD  drift in the latest period, flagged since 2026-11-06"
    assert "plan" not in text
    verbose = periods_to_text(result, verbose=True)
    assert "plan  .. . ...  ok in every period" in verbose


def test_markdown_tables_of_columns_and_periods(result: PeriodComparison) -> None:
    md = periods_to_markdown(result, title="Daily batches")
    assert md.startswith("# Daily batches\n\n**Status: DRIFT** (worst period)")
    assert "| `age` | drift | 2026-11-06 | 3 |" in md
    assert "| 2026-11-03 | 0 | not compared |  |" in md
    assert "| 2026-11-07 | 300 | drift | `age` |" in md
    assert "| 2026-11-01 | 297 | ok |  |" in md  # three rows lost their timestamp


def test_json_lists_every_period_with_its_comparison(result: PeriodComparison) -> None:
    data = json.loads(periods_to_json(result))
    assert data["mode"] == "periods" and data["status"] == "drift"
    assert data["latest"] == "2026-11-08" and data["missing_time"] == 3
    age = next(c for c in data["columns"] if c["column"] == "age")
    assert age["onset"] == "2026-11-06" and age["periods_flagged"] == 3
    assert age["statuses"] == ["ok", "ok", None, "ok", None, "drift", "drift", "drift"]
    third = data["periods"][2]
    assert third == {
        "label": "2026-11-03",
        "start": "2026-11-03T00:00:00",
        "end": "2026-11-04T00:00:00",
        "n_rows": 0,
        "status": None,
        "baseline": None,
        "comparison": None,
    }
    assert data["against"] == "reference" and data["n_reference"] == 4_000
    last = result.periods[-1].comparison
    assert last is not None
    assert data["periods"][-1]["comparison"] == json.loads(json.dumps(to_dict(last)))
    assert periods_to_dict(result, max_values=0)["periods"][0]["comparison"] is not None


def test_reports_say_what_each_period_was_compared_with(previous: PeriodComparison) -> None:
    text = periods_to_text(previous)
    lines = text.splitlines()
    assert lines[0] == "status: DRIFT (worst period); latest period 2026-11-08: OK"
    assert lines[1].startswith("rows: 4000 reference, 1837 current in 8 periods")
    assert "each with the previous compared period (the first with the reference)" in lines[1]
    assert lines[5] == "age  .. . D..  ok in the latest period, flagged in 1 period"
    assert "Against" not in periods_to_markdown(replace(previous, against="reference"))

    md = periods_to_markdown(previous)
    assert "| Period | Rows | Against | Status | Flagged columns |" in md
    assert "| 2026-11-01 | 297 | reference | ok |  |" in md
    assert "| 2026-11-03 | 0 | - | not compared |  |" in md
    assert "| 2026-11-04 | 300 | 2026-11-02 | ok |  |" in md
    assert "| 2026-11-06 | 300 | 2026-11-04 | drift | `age` |" in md
    assert "| `age` | ok | - | 1 |" in md

    page = periods_to_html(previous)
    assert_self_contained(page)
    assert "300 rows, against 2026-11-04</span>" in page
    assert "297 rows, against reference</span>" in page

    data = periods_to_dict(previous)
    assert data["against"] == "previous" and data["n_reference"] == 4_000
    assert [p["baseline"] for p in data["periods"]] == [
        None,
        "2026-11-01",
        None,
        "2026-11-02",
        None,
        "2026-11-04",
        "2026-11-06",
        "2026-11-07",
    ]


def test_a_report_by_period_is_not_a_previous_report(
    result: PeriodComparison, tmp_path: Path
) -> None:
    path = tmp_path / "periods.json"
    path.write_text(periods_to_json(result), encoding="utf-8")
    with pytest.raises(ValueError, match="report by period"):
        read_report(path)


def _grid_rows(page: str) -> dict[str, list[tuple[str, str | None]]]:
    """Each grid row's cells as (status class, linked anchor or None)."""
    rows = {}
    for name, cells in re.findall(r'<tr><td class="name[^"]*">(.*?)</td>(.*?)</tr>', page):
        rows[re.sub(r"</?code>", "", name)] = [
            (cls, href or None)
            for cls, href in re.findall(r'<td class="cell (\w+)">(?:<a href="#([\w-]+)")?', cells)
        ]
    return rows


def test_html_grid_follows_the_column_statuses(result: PeriodComparison) -> None:
    page = periods_to_html(result, title="Daily batches")
    assert_self_contained(page)
    assert "<title>Daily batches</title>" in page
    rows = _grid_rows(page)
    assert list(rows) == ["age"]  # plan is ok throughout and only listed
    assert "Ok in every period: <code>plan</code>." in page
    expected = [
        ("none", None) if s is None else (s.value, f"period-{j}")
        for j, s in enumerate(result.column_statuses("age"))
    ]
    assert rows["age"] == expected
    assert "<td>2026-11-06</td>" in page  # onset in the column table


def test_html_period_sections(result: PeriodComparison) -> None:
    page = periods_to_html(result)
    sections = re.findall(r'<section class="period" id="(period-\d+)">(.*?)</section>', page)
    assert [a for a, _ in sections] == [f"period-{j}" for j in range(len(result.periods))]
    gap = sections[2][1]
    assert "2026-11-03" in gap and "not compared, 0 rows" in gap
    assert 'title="2026-11-05: not compared (40 rows)"' in page
    last = sections[-1][1]
    assert '<span class="pill drift">drift</span> <code>age</code>: PSI' in last
    assert "findings" not in sections[0][1]  # an ok period has nothing to list


def test_html_table_row_only_when_a_table_finding_is_flagged() -> None:
    rng = np.random.default_rng(3)
    reference = pd.DataFrame({"x": rng.normal(size=3_000)})
    days = []
    for day in ("2026-11-01", "2026-11-02"):
        part = pd.DataFrame({"x": rng.normal(size=400), "at": pd.Timestamp(day)})
        if day == "2026-11-02":
            part = pd.concat([part, part.iloc[:80]], ignore_index=True)  # repeated rows
        days.append(part)
    res = compare_periods(reference, pd.concat(days, ignore_index=True), time_column="at")
    rows = _grid_rows(periods_to_html(res))
    assert rows["(table)"] == [("ok", "period-0"), ("drift", "period-1")]

    clean = compare_periods(reference, days[0], time_column="at")
    page = periods_to_html(clean)
    assert "(table)" not in page and "No column was flagged in any period." in page
    assert _grid_rows(page) == {}
    assert clean.status is Status.OK


def test_html_escapes_column_names_and_title() -> None:
    rng = np.random.default_rng(4)
    reference = pd.DataFrame({"<b>": rng.normal(size=2_000)})
    current = pd.DataFrame(
        {"<b>": rng.normal(3, 1, 500), "at": pd.date_range("2026-11-01", periods=500, freq="h")}
    )
    page = periods_to_html(
        compare_periods(reference, current, time_column="at", freq="W"), title="a & b"
    )
    assert "<title>a &amp; b</title>" in page and "<code>&lt;b&gt;</code>" in page
    assert_self_contained(page)


def test_reports_name_the_season(tables: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    res = compare_periods(*tables, time_column="created_at", against="season", season=2)
    lines = periods_to_text(res).splitlines()
    assert (
        "each with the compared period a season of 2 periods earlier "
        "(the reference when there is none)" in lines[1]
    )
    md = periods_to_markdown(res)
    assert "| Period | Rows | Against | Status | Flagged columns |" in md
    assert "| 2026-11-07 | 300 | 2026-11-01 | drift | `age` |" in md
    assert "| 2026-11-08 | 300 | 2026-11-06 | ok |  |" in md
    assert "300 rows, against 2026-11-01</span>" in periods_to_html(res)

    data = periods_to_dict(res)
    assert data["against"] == "season" and data["season"] == 2
    assert [p["baseline"] for p in data["periods"]] == [
        None,
        None,
        None,
        "2026-11-02",
        None,
        "2026-11-04",
        "2026-11-01",
        "2026-11-06",
    ]
    assert periods_to_dict(compare_periods(*tables, time_column="created_at"))["season"] is None
