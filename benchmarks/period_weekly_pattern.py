"""Daily periods of data with a weekly pattern, compared three ways.

The reference holds two weeks of rows and the current table four weeks, 400
rows a day. On Saturdays and Sundays the order value is higher by ``EFFECT``
standard deviations (on the log scale) and the app share of the device mix
doubles, as in shops where people browse on their phones at the weekend.
Nothing else changes, so every flagged day is a false alarm of the
comparison mode, not of chance alone.

A second table adds a lasting step from Wednesday of the third week (order
values 0.5 standard deviations higher on every day) and counts how often the
step day is flagged and how many days after it are.

Usage::

    python benchmarks/period_weekly_pattern.py [N_RUNS]   # default: 50
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from ds_radar import Status, compare_periods
from ds_radar.periods import Against

EFFECT = 0.5
ROWS = 400
STEP_DAY = 16  # Wednesday of the third week, counted from Monday 2026-11-02 as day 0
MODES: list[tuple[Against, int | None]] = [("reference", None), ("previous", None), ("season", 7)]


def day_rows(rng: np.random.Generator, day: pd.Timestamp, step: float) -> pd.DataFrame:
    weekend = day.day_of_week >= 5
    shift = (EFFECT if weekend else 0.0) + step
    app = 0.5 if weekend else 0.25
    return pd.DataFrame(
        {
            "created_at": day + pd.to_timedelta(rng.uniform(0, 86_399, ROWS), "s"),
            "order_value": rng.lognormal(3.5 + 0.6 * shift, 0.6, ROWS),
            "n_items": rng.poisson(2.4, ROWS),
            "device": rng.choice(["app", "web"], ROWS, p=[app, 1 - app]),
            "country": rng.choice(["us", "ca", "mx"], ROWS, p=[0.7, 0.2, 0.1]),
        }
    )


def table(rng: np.random.Generator, start: str, n_days: int, step_from: int | None) -> pd.DataFrame:
    days = pd.date_range(start, periods=n_days, freq="D")
    parts = [
        day_rows(rng, day, 0.5 if step_from is not None and i >= step_from else 0.0)
        for i, day in enumerate(days)
    ]
    return pd.concat(parts, ignore_index=True)


def run(n_runs: int, step_from: int | None, seed: int) -> dict[str, list[list[bool]]]:
    """Per mode, per run, whether each of the 28 days was flagged."""
    rng = np.random.default_rng(seed)
    flags: dict[str, list[list[bool]]] = {against: [] for against, _ in MODES}
    for _ in range(n_runs):
        reference = table(rng, "2026-10-05", 14, None).drop(columns="created_at")
        current = table(rng, "2026-11-02", 28, step_from)
        for against, season in MODES:
            res = compare_periods(
                reference, current, time_column="created_at", against=against, season=season
            )
            flags[against].append([p.status is not Status.OK for p in res.periods])
    return flags


def main() -> None:
    n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    start = time.perf_counter()
    print(f"{n_runs} runs, 28 days of {ROWS} rows, weekend effect {EFFECT} sd")
    print()
    print("no change: share of days flagged")
    print("against    all days  weekdays  weekends  weeks 2-4")
    weekend = np.array([pd.Timestamp("2026-11-02").day_of_week + i for i in range(28)]) % 7 >= 5
    for against, days in run(n_runs, None, seed=1).items():
        f = np.array(days)
        print(
            f"{against:<9}  {f.mean():>8.1%}  {f[:, ~weekend].mean():>8.1%}  "
            f"{f[:, weekend].mean():>8.1%}  {f[:, 7:].mean():>9.1%}"
        )
    print()
    print(f"step of 0.5 sd from day {STEP_DAY}: step day flagged, days flagged after it")
    print("against    step day  next 6 days  days 23-27")
    for against, days in run(n_runs, STEP_DAY, seed=2).items():
        f = np.array(days)
        print(
            f"{against:<9}  {f[:, STEP_DAY].mean():>8.1%}  "
            f"{f[:, STEP_DAY + 1 : STEP_DAY + 7].mean():>11.1%}  "
            f"{f[:, STEP_DAY + 7 :].mean():>10.1%}"
        )
    print(f"({time.perf_counter() - start:.0f} s)")


if __name__ == "__main__":
    main()
