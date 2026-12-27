"""Compare a current table with the reference one calendar period at a time.

:func:`ds_radar.compare.compare` says whether a current snapshot differs from
the reference. When the current table spans several days or months (a
backfill, a month of appended batches), :func:`compare_periods` slices it by a
timestamp column and compares every slice with the same reference, which
shows when a problem started and whether it is still there.

With ``against="previous"`` each period is compared with the one before it
instead, for data with a trend or a seasonal mix where only a sudden change
matters. With ``against="season"`` each period is compared with the period
one season earlier (a day with the same weekday a week before), for data with
a regular pattern within the season.

Every period between the first and the last timestamp is listed, so a gap in
the data shows up as a period with no rows. Periods with fewer than
``min_rows`` rows are listed but not compared: a slice of a few rows can make
a column look constant or empty without anything having changed.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from ds_radar.compare import Comparison, Status, compare

# Slicing a year of data by day gives 365 periods; a timestamp decades off
# (a 1970 default, a two-digit year) gives tens of thousands, nearly all empty.
MAX_PERIODS = 1_000

Against = Literal["reference", "previous", "season"]


@dataclass(frozen=True)
class Period:
    """One calendar period of the current table.

    ``comparison`` is ``None`` when the period had fewer than the minimum
    number of rows (zero for a gap in the data) and was not compared.
    ``baseline`` is the label of the period it was compared with, ``None``
    when it was compared with the reference or not at all.
    """

    label: str
    period: pd.Period
    n_rows: int
    comparison: Comparison | None
    baseline: str | None = None

    @property
    def start(self) -> pd.Timestamp:
        return self.period.start_time

    @property
    def end(self) -> pd.Timestamp:
        """Start of the next period: the period covers ``[start, end)``."""
        return (self.period + 1).start_time

    @property
    def status(self) -> Status | None:
        return None if self.comparison is None else self.comparison.status


@dataclass(frozen=True)
class PeriodComparison:
    """Result of :func:`compare_periods`.

    ``missing_time`` counts rows of the current table without a timestamp,
    which belong to no period and are not compared. ``against`` and
    ``season`` are as passed to :func:`compare_periods` (``season`` is
    ``None`` unless ``against`` is ``"season"``).
    """

    time_column: str
    freq: str
    min_rows: int
    periods: list[Period]
    missing_time: int = 0
    against: Against = "reference"
    season: int | None = None

    @property
    def compared(self) -> list[Period]:
        return [p for p in self.periods if p.comparison is not None]

    @property
    def n_reference(self) -> int:
        """Rows of the reference table (the first compared period is always compared with it)."""
        first = self.compared[0].comparison
        assert first is not None
        return first.duplicates.n_reference

    @property
    def latest(self) -> Period:
        """The last period that was compared."""
        return self.compared[-1]

    @property
    def status(self) -> Status:
        """Worst status over the compared periods."""
        return max(
            (p.comparison.status for p in self.periods if p.comparison is not None),
            key=lambda s: s.rank,
        )

    @property
    def columns(self) -> list[str]:
        """Columns compared in at least one period, in table order."""
        names: dict[str, None] = {}
        for p in self.compared:
            assert p.comparison is not None
            names.update((c.column, None) for c in p.comparison.columns)
        return list(names)

    def column_statuses(self, column: str) -> list[Status | None]:
        """Status of ``column`` in every period, ``None`` where it was not compared."""
        out: list[Status | None] = []
        for p in self.periods:
            report = None
            if p.comparison is not None:
                report = next((c for c in p.comparison.columns if c.column == column), None)
            out.append(None if report is None else report.status)
        if all(s is None for s in out):
            raise KeyError(column)
        return out

    def statuses(self) -> pd.DataFrame:
        """Status of every column (rows) in every period (columns).

        Cells hold ``"ok"``, ``"warn"`` or ``"drift"``, and ``None`` for
        periods that were not compared.
        """
        names = self.columns
        row = {name: i for i, name in enumerate(names)}
        cells: list[list[str | None]] = [[None] * len(self.periods) for _ in names]
        for j, p in enumerate(self.periods):
            if p.comparison is not None:
                for c in p.comparison.columns:
                    cells[row[c.column]][j] = c.status.value
        return pd.DataFrame(
            cells, index=names, columns=[p.label for p in self.periods], dtype=object
        )

    def values(self, check: str) -> pd.DataFrame:
        """Value of one check (``"psi"``, ``"ks"``, ``"missing"``, ...) per column and period.

        ``NaN`` where the period was not compared or the column has no such
        finding, e.g. ``"ks"`` for a categorical column.
        """
        out = pd.DataFrame(
            np.nan, index=self.columns, columns=[p.label for p in self.periods], dtype=float
        )
        for p in self.compared:
            assert p.comparison is not None
            for c in p.comparison.columns:
                for f in c.findings:
                    if f.check == check and f.value is not None:
                        out.loc[c.column, p.label] = f.value
        return out

    def onset(self, column: str, at_least: Status = Status.WARN) -> Period | None:
        """First period from which ``column`` is ``at_least`` flagged up to the latest one.

        Periods that were not compared are passed over. ``None`` when the
        column is below ``at_least`` in the latest compared period: a problem
        that went away has no onset. A column in no compared period raises
        ``KeyError``.
        """
        start: Period | None = None
        for p, status in zip(
            reversed(self.periods), reversed(self.column_statuses(column)), strict=True
        ):
            if status is None:
                continue
            if status.rank < at_least.rank:
                break
            start = p
        return start

    def flagged(self, at_least: Status = Status.WARN) -> list[str]:
        """Columns that are ``at_least`` flagged in some compared period."""
        hit: dict[str, None] = {}
        for p in self.compared:
            assert p.comparison is not None
            hit.update((name, None) for name in p.comparison.flagged(at_least))
        return [c for c in self.columns if c in hit]


def _period_labels(times: pd.Series, freq: str) -> pd.Series:
    if not pd.api.types.is_datetime64_any_dtype(times.dtype):
        raise ValueError(
            f"time column {times.name!r} must hold timestamps, got dtype {times.dtype}; "
            "parse it first (on the command line: --dates)"
        )
    if isinstance(times.dtype, pd.DatetimeTZDtype):
        # periods have no time zone: slice by the local calendar of the data
        times = times.dt.tz_localize(None)
    try:
        return times.dt.to_period(freq)
    except (ValueError, TypeError) as e:
        raise ValueError(f"invalid period frequency {freq!r}: {e}") from None


def compare_periods(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    time_column: str,
    freq: str = "D",
    min_rows: int = 100,
    against: Against = "reference",
    season: int | None = None,
    ignore: Iterable[str] = (),
    keys: Sequence[str] | None = None,
    **kwargs: Any,
) -> PeriodComparison:
    """Compare each calendar period of ``current`` with ``reference``.

    ``current`` is sliced by ``time_column`` into periods of ``freq``, a pandas
    period alias such as ``"D"``, ``"W"``, ``"M"`` or ``"Q"``; time-zone-aware
    timestamps are sliced by their local calendar. Each period with at least
    ``min_rows`` rows is compared with the whole of ``reference`` by
    :func:`~ds_radar.compare.compare`, which receives ``ignore``, ``keys`` and
    every other keyword argument unchanged. The time column is added to
    ``ignore``: it differs between periods by construction.

    With ``against="previous"`` each compared period is compared with the
    last compared period before it, and the first one with ``reference``.
    Gaps and periods shorter than ``min_rows`` are passed over, so the
    baseline is always a period that was itself compared. A change then
    shows in the period where it happens; once the data settles at the new
    level, the following periods are ``ok`` again.

    With ``against="season"`` each compared period is compared with the
    latest compared period a whole number of ``season`` periods before it
    (``season=7`` with daily periods: the same weekday a week earlier, or two
    weeks earlier if that day was a gap), and with ``reference`` when there
    is none, as in the first season. A pattern that repeats every season is
    then not flagged; a lasting change is flagged for one season, until the
    periods it is compared with have changed too.

    Raises ``ValueError`` when the time column is missing, does not hold
    timestamps or is one of ``keys``, when the periods would number more than
    :data:`MAX_PERIODS`, when no period has ``min_rows`` rows, and when
    ``season`` is missing with ``against="season"`` (or given without it).
    """
    if min_rows < 1:
        raise ValueError(f"min_rows must be at least 1, got {min_rows}")
    if against not in ("reference", "previous", "season"):
        raise ValueError(f"against must be 'reference', 'previous' or 'season', got {against!r}")
    if against == "season":
        if season is None:
            raise ValueError(
                "against='season' needs season, the number of periods in a season "
                "(7 for days in a week)"
            )
        if isinstance(season, bool) or not isinstance(season, (int, np.integer)) or season < 1:
            raise ValueError(f"season must be a positive integer, got {season!r}")
        season = int(season)
    elif season is not None:
        raise ValueError(f"season is only used with against='season', not {against!r}")
    time_column = str(time_column)
    current = current.rename(columns=str)
    if time_column not in current.columns:
        raise ValueError(f"time column {time_column!r} is not in the current table")
    if keys is not None and time_column in map(str, keys):
        raise ValueError(f"the time column {time_column!r} cannot be a key column")

    labels = _period_labels(current[time_column], freq)
    missing_time = int(labels.isna().sum())
    if missing_time == len(labels):
        raise ValueError(f"time column {time_column!r} has no timestamps")
    first, last = labels.min(), labels.max()
    span = pd.period_range(first, last, freq=first.freq)
    if len(span) > MAX_PERIODS:
        raise ValueError(
            f"timestamps from {first} to {last} make {len(span)} periods of {freq!r}, more "
            f"than {MAX_PERIODS}; check for out-of-range timestamps or use a longer period"
        )

    ignored = [str(c) for c in ignore]
    if time_column not in ignored:
        ignored.append(time_column)
    parts = dict(iter(current.groupby(labels, sort=True)))
    periods = []
    # The latest compared period of each phase (position modulo the season);
    # "previous" is a season of one period.
    latest: dict[int, tuple[pd.DataFrame, str]] = {}
    length = {"reference": 0, "previous": 1, "season": season}[against]
    for i, p in enumerate(span):
        part = parts.get(p)
        n = 0 if part is None else len(part)
        if part is None or n < min_rows:
            periods.append(Period(str(p), p, n, None))
            continue
        phase = i % length if length else 0
        baseline, baseline_label = latest.get(phase, (reference, None))
        comparison = compare(baseline, part, ignore=ignored, keys=keys, **kwargs)
        periods.append(Period(str(p), p, n, comparison, baseline_label))
        if length:
            latest[phase] = (part, str(p))
    if not any(p.comparison is not None for p in periods):
        raise ValueError(
            f"no period of {freq!r} has at least {min_rows} rows; "
            "use a longer period or a lower min_rows"
        )
    return PeriodComparison(time_column, freq, min_rows, periods, missing_time, against, season)
