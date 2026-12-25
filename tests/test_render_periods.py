import numpy as np
import pandas as pd
import pytest

from ds_radar.periods import PeriodComparison, compare_periods
from ds_radar.render_periods import periods_to_markdown, periods_to_text


@pytest.fixture(scope="module")
def result() -> PeriodComparison:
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
    return compare_periods(reference, current, time_column="created_at")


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
