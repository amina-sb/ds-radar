import numpy as np
import pandas as pd
import pytest

from ds_radar.compare import Status, compare
from ds_radar.periods import MAX_PERIODS, compare_periods


def _rows(rng: np.random.Generator, n: int, shift: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": rng.normal(40 + shift, 10, n),
            "plan": rng.choice(["free", "pro", "team"], n, p=[0.7, 0.25, 0.05]),
        }
    )


def _daily(
    rng: np.random.Generator, days: pd.DatetimeIndex, n: int, shift_from: str | None = None
) -> pd.DataFrame:
    parts = []
    for day in days:
        shift = 10.0 if shift_from is not None and day >= pd.Timestamp(shift_from) else 0.0
        part = _rows(rng, n, shift)
        part["created_at"] = day + pd.to_timedelta(rng.uniform(0, 86_399, n), "s")
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="module")
def drifting() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    reference = _rows(rng, 5_000)
    days = pd.date_range("2026-11-01", periods=12, freq="D")
    current = _daily(rng, days, 400, shift_from="2026-11-08")
    return reference, current


def test_onset_is_the_day_the_shift_starts(drifting: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    reference, current = drifting
    res = compare_periods(reference, current, time_column="created_at")
    assert [p.label for p in res.periods][:2] == ["2026-11-01", "2026-11-02"]
    assert len(res.periods) == len(res.compared) == 12
    onset = res.onset("age", Status.DRIFT)
    assert onset is not None and onset.label == "2026-11-08"
    assert res.onset("plan") is None
    assert res.flagged() == ["age"]
    assert res.status is Status.DRIFT and res.latest.label == "2026-11-12"
    assert res.columns == ["age", "plan"]
    assert res.column_statuses("age") == [Status.OK] * 7 + [Status.DRIFT] * 5
    statuses = res.statuses()
    assert list(statuses.index) == ["age", "plan"]
    assert set(statuses.loc["age", :"2026-11-07"]) == {"ok"}
    assert set(statuses.loc["age", "2026-11-08":]) == {"drift"}


def test_each_period_is_compared_like_its_own_slice(
    drifting: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    reference, current = drifting
    res = compare_periods(reference, current, time_column="created_at")
    day = current[current["created_at"].dt.normalize() == "2026-11-09"]
    alone = compare(reference, day, ignore=["created_at"])
    period = res.periods[8]
    assert period.label == "2026-11-09" and period.n_rows == len(day)
    assert period.comparison is not None
    assert period.comparison.column("age").findings == alone.column("age").findings
    assert period.start == pd.Timestamp("2026-11-09")
    assert period.end == pd.Timestamp("2026-11-10")
    psi = res.values("psi")
    assert psi.loc["age", "2026-11-09"] == alone.column("age").drift["psi"].statistic
    assert np.isnan(res.values("ks").loc["plan"]).all()


def test_gaps_and_short_periods_are_listed_but_not_compared() -> None:
    rng = np.random.default_rng(1)
    reference = _rows(rng, 3_000)
    current = _daily(rng, pd.date_range("2026-11-01", periods=6, freq="D"), 300)
    current = current[current["created_at"].dt.day != 3]  # no data on the 3rd
    short = current["created_at"].dt.day == 5
    current = current[~short | (rng.random(len(current)) < 0.1)]  # ~30 rows on the 5th
    res = compare_periods(reference, current, time_column="created_at", min_rows=100)
    by_label = {p.label: p for p in res.periods}
    assert len(res.periods) == 6
    assert by_label["2026-11-03"].n_rows == 0 and by_label["2026-11-03"].comparison is None
    assert 0 < by_label["2026-11-05"].n_rows < 100 and by_label["2026-11-05"].status is None
    assert [p.label for p in res.compared] == [
        "2026-11-01",
        "2026-11-02",
        "2026-11-04",
        "2026-11-06",
    ]
    assert res.statuses()["2026-11-03"].isna().all()
    assert [s is None for s in res.column_statuses("age")] == [
        False,
        False,
        True,
        False,
        True,
        False,
    ]


def test_onset_passes_over_uncompared_periods_and_needs_the_latest_flagged() -> None:
    rng = np.random.default_rng(2)
    reference = _rows(rng, 3_000)
    days = pd.date_range("2026-11-01", periods=6, freq="D")
    current = _daily(rng, days, 300, shift_from="2026-11-03")
    current = current[current["created_at"].dt.day != 4]
    onset = compare_periods(reference, current, time_column="created_at").onset("age")
    assert onset is not None and onset.label == "2026-11-03"

    # back to normal on the last day: the problem has no onset any more
    healed = _daily(rng, days[-1:] + pd.Timedelta(days=1), 300)
    res = compare_periods(reference, pd.concat([current, healed]), time_column="created_at")
    assert res.onset("age") is None
    assert res.flagged() == ["age"] and res.status is Status.DRIFT
    with pytest.raises(KeyError):
        res.onset("nope")
    with pytest.raises(KeyError):
        res.column_statuses("nope")


def test_monthly_periods_and_time_zones() -> None:
    rng = np.random.default_rng(3)
    reference = _rows(rng, 2_000)
    current = _rows(rng, 600)
    # local midnight of 1 Dec in New York is 05:00 UTC: by the local calendar
    # these rows belong to November
    utc = pd.Timestamp("2026-12-01 03:00", tz="UTC")
    times = pd.Series([utc] * 200 + [utc + pd.Timedelta(days=2)] * 400)
    current["created_at"] = times.dt.tz_convert("America/New_York")
    res = compare_periods(reference, current, time_column="created_at", freq="M")
    assert [(p.label, p.n_rows) for p in res.periods] == [("2026-11", 200), ("2026-12", 400)]


def test_rows_without_a_timestamp_are_counted() -> None:
    rng = np.random.default_rng(4)
    reference = _rows(rng, 2_000)
    current = _daily(rng, pd.date_range("2026-11-01", periods=2, freq="D"), 200)
    current.loc[:9, "created_at"] = pd.NaT
    res = compare_periods(reference, current, time_column="created_at")
    assert res.missing_time == 10
    assert sum(p.n_rows for p in res.periods) == len(current) - 10


def test_other_arguments_go_to_compare() -> None:
    rng = np.random.default_rng(5)
    reference = _rows(rng, 2_000)
    current = _daily(rng, pd.date_range("2026-11-01", periods=2, freq="D"), 300)
    res = compare_periods(
        reference, current, time_column="created_at", ignore=["plan"], kinds={"age": "numeric"}
    )
    comparison = res.latest.comparison
    assert comparison is not None
    assert comparison.ignored == ["plan", "created_at"]
    assert [c.column for c in comparison.columns] == ["age"]


def test_weighted_periods_keep_the_column_grid(
    drifting: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    reference, current = drifting
    res = compare_periods(reference, current, time_column="created_at", weights={"age": 0.0})
    # age still drifts from the 8th in the grid, but holds no weight
    assert res.column_statuses("age") == [Status.OK] * 7 + [Status.DRIFT] * 5
    assert res.onset("age") is not None
    assert all(p.status is Status.OK for p in res.periods)
    assert res.status is Status.OK


def test_against_previous_flags_a_step_only_where_it_happens(
    drifting: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    reference, current = drifting
    res = compare_periods(reference, current, time_column="created_at", against="previous")
    assert res.against == "previous"
    assert res.column_statuses("age") == [Status.OK] * 7 + [Status.DRIFT] + [Status.OK] * 4
    assert res.flagged() == ["age"]
    # settled at the new level: nothing is wrong now, so there is no onset
    assert res.onset("age") is None and res.latest.status is Status.OK
    labels = [p.label for p in res.periods]
    assert [p.baseline for p in res.periods] == [None, *labels[:-1]]
    assert res.n_reference == len(reference)

    day8 = current[current["created_at"].dt.normalize() == "2026-11-08"]
    day7 = current[current["created_at"].dt.normalize() == "2026-11-07"]
    alone = compare(day7, day8, ignore=["created_at"])
    assert res.periods[7].comparison is not None
    assert res.periods[7].comparison.column("age").findings == alone.column("age").findings


def test_against_previous_does_not_flag_a_slow_trend() -> None:
    rng = np.random.default_rng(8)
    reference = _rows(rng, 5_000)
    parts = []
    for i, day in enumerate(pd.date_range("2026-11-01", periods=12, freq="D")):
        part = _rows(rng, 400, shift=1.0 * i)  # a tenth of a standard deviation a day
        part["created_at"] = day + pd.Timedelta(hours=12)
        parts.append(part)
    current = pd.concat(parts, ignore_index=True)

    fixed = compare_periods(reference, current, time_column="created_at")
    assert fixed.latest.status is Status.DRIFT and "age" in fixed.flagged()
    previous = compare_periods(reference, current, time_column="created_at", against="previous")
    assert previous.flagged() == [] and previous.status is Status.OK


def test_against_previous_passes_over_gaps_and_short_periods() -> None:
    rng = np.random.default_rng(9)
    reference = _rows(rng, 3_000)
    current = _daily(rng, pd.date_range("2026-11-01", periods=5, freq="D"), 300)
    current = current[current["created_at"].dt.day != 2]
    short = current["created_at"].dt.day == 4
    current = current[~short | (rng.random(len(current)) < 0.1)]
    res = compare_periods(reference, current, time_column="created_at", against="previous")
    assert [(p.label, p.baseline) for p in res.periods] == [
        ("2026-11-01", None),
        ("2026-11-02", None),
        ("2026-11-03", "2026-11-01"),
        ("2026-11-04", None),
        ("2026-11-05", "2026-11-03"),
    ]
    assert res.periods[3].comparison is None


def _weekly(
    rng: np.random.Generator, days: pd.DatetimeIndex, n: int, step_from: str | None = None
) -> pd.DataFrame:
    """Daily rows whose age is 12 years higher on weekends, plus 10 from ``step_from``."""
    parts = []
    for day in days:
        shift = 12.0 if day.day_of_week >= 5 else 0.0
        if step_from is not None and day >= pd.Timestamp(step_from):
            shift += 10.0
        part = _rows(rng, n, shift)
        part["created_at"] = day + pd.Timedelta(hours=12)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="module")
def weekly() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(10)
    reference = _weekly(rng, pd.date_range("2026-10-05", periods=14, freq="D"), 400)
    days = pd.date_range("2026-11-02", periods=28, freq="D")  # four weeks from a Monday
    return reference.drop(columns="created_at"), _weekly(rng, days, 400, step_from="2026-11-18")


def test_against_season_does_not_flag_a_weekly_pattern(
    weekly: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    reference, current = weekly
    res = compare_periods(
        reference,
        current[current["created_at"] < "2026-11-16"],
        time_column="created_at",
        against="season",
        season=7,
    )
    assert res.against == "season" and res.season == 7
    labels = [p.label for p in res.periods]
    assert [p.baseline for p in res.periods] == [None] * 7 + labels[:7]
    assert all(p.status is Status.OK for p in res.periods[7:])
    assert res.n_reference == len(reference)

    # Day to day, every Saturday and Monday breaks from the day before.
    previous = compare_periods(
        reference,
        current[current["created_at"] < "2026-11-16"],
        time_column="created_at",
        against="previous",
    )
    flagged = [
        p.period.start_time.day_name() for p in previous.periods[1:] if p.status is not Status.OK
    ]
    assert flagged == ["Saturday", "Monday", "Saturday"]


def test_against_season_flags_a_step_for_one_season(
    weekly: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    reference, current = weekly
    res = compare_periods(reference, current, time_column="created_at", against="season", season=7)
    statuses = res.column_statuses("age")
    assert statuses[7:16] == [Status.OK] * 9
    assert statuses[16:23] == [Status.DRIFT] * 7  # 2026-11-18 to 2026-11-24
    assert statuses[23:] == [Status.OK] * 5
    assert res.onset("age") is None and res.latest.status is Status.OK


def test_against_season_passes_over_gaps_and_short_periods() -> None:
    rng = np.random.default_rng(11)
    reference = _rows(rng, 3_000)
    current = _daily(rng, pd.date_range("2026-11-01", periods=8, freq="D"), 300)
    current = current[current["created_at"].dt.day != 4]  # a gap: day 7 has no baseline
    short = current["created_at"].dt.day == 2
    current = current[~short | (rng.random(len(current)) < 0.1)]
    res = compare_periods(reference, current, time_column="created_at", against="season", season=3)
    assert [(p.label[-2:], p.baseline) for p in res.periods] == [
        ("01", None),
        ("02", None),
        ("03", None),
        ("04", None),
        ("05", None),
        ("06", "2026-11-03"),
        ("07", "2026-11-01"),
        ("08", "2026-11-05"),
    ]
    assert res.periods[1].comparison is None and res.periods[3].comparison is None
    assert res.periods[4].comparison is not None


def test_season_of_one_period_is_the_previous_period(
    drifting: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    reference, current = drifting
    season = compare_periods(
        reference, current, time_column="created_at", against="season", season=1
    )
    previous = compare_periods(reference, current, time_column="created_at", against="previous")
    assert [p.baseline for p in season.periods] == [p.baseline for p in previous.periods]
    assert season.statuses().equals(previous.statuses())


@pytest.mark.parametrize(
    ("against", "season", "match"),
    [
        ("season", None, "needs season"),
        ("season", 0, "positive integer"),
        ("season", 2.5, "positive integer"),
        ("season", True, "positive integer"),
        ("previous", 7, "only used with against='season'"),
        ("reference", 7, "only used with against='season'"),
    ],
)
def test_season_is_checked(against: str, season: object, match: str) -> None:
    rng = np.random.default_rng(12)
    reference = _rows(rng, 500)
    current = _daily(rng, pd.date_range("2026-11-01", periods=2, freq="D"), 150)
    with pytest.raises(ValueError, match=match):
        compare_periods(
            reference,
            current,
            time_column="created_at",
            against=against,
            season=season,  # type: ignore[arg-type]
        )


def test_input_errors() -> None:
    rng = np.random.default_rng(6)
    reference = _rows(rng, 500)
    current = _daily(rng, pd.date_range("2026-11-01", periods=2, freq="D"), 150)
    with pytest.raises(ValueError, match="not in the current table"):
        compare_periods(reference, current, time_column="ts")
    with pytest.raises(ValueError, match="must hold timestamps"):
        compare_periods(reference, current, time_column="plan")
    with pytest.raises(ValueError, match="cannot be a key"):
        compare_periods(reference, current, time_column="created_at", keys=["created_at"])
    with pytest.raises(ValueError, match="invalid period frequency"):
        compare_periods(reference, current, time_column="created_at", freq="fortnight")
    with pytest.raises(ValueError, match="no period"):
        compare_periods(reference, current, time_column="created_at", min_rows=1_000)
    with pytest.raises(ValueError, match="min_rows"):
        compare_periods(reference, current, time_column="created_at", min_rows=0)
    with pytest.raises(ValueError, match="against"):
        compare_periods(reference, current, time_column="created_at", against="first")  # type: ignore[arg-type]
    none = current.assign(created_at=pd.NaT)
    with pytest.raises(ValueError, match="no timestamps"):
        compare_periods(reference, none, time_column="created_at")


def test_a_far_off_timestamp_is_reported_not_sliced() -> None:
    rng = np.random.default_rng(7)
    reference = _rows(rng, 500)
    current = _daily(rng, pd.date_range("2026-11-01", periods=2, freq="D"), 150)
    current.loc[0, "created_at"] = pd.Timestamp("1970-01-01")
    with pytest.raises(ValueError, match=f"more than {MAX_PERIODS}"):
        compare_periods(reference, current, time_column="created_at")
    res = compare_periods(reference, current, time_column="created_at", freq="Y")
    assert len(res.periods) == 2026 - 1970 + 1
