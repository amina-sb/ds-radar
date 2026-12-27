"""How often compare_periods flags something when nothing changed.

Each period of the current table is a fresh sample from the reference's
distribution, so every warn or drift is a false alarm. Every check is gated by
its test at ``alpha``, but a comparison runs several checks on every column
and ``compare_periods`` runs one comparison per period, so the chance that
the worst period is flagged grows with the number of periods. The table gives
that chance for a few period counts and sizes, at the default ``alpha`` and at
``alpha`` divided by the number of periods, for periods compared with the
reference, with the previous period (``against="previous"``) and with the
period a week earlier (``against="season"``, ``season=7``; with seven periods
or fewer that is the reference, so only thirty periods are run).

Usage::

    python benchmarks/period_false_alarms.py [N_RUNS]   # default: 200
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from ds_radar import Status, Thresholds, compare_periods
from ds_radar.periods import Against

N_REFERENCE = 5_000


def table(rng: np.random.Generator, n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": rng.normal(40, 11, n).round(),
            "income": rng.lognormal(10.8, 0.6, n),
            "n_orders": rng.poisson(3.2, n),
            "score": rng.normal(0.0, 1.0, n),
            "plan": rng.choice(["free", "pro", "team"], n, p=[0.68, 0.24, 0.08]),
            "device": rng.choice(["ios", "android", "web"], n, p=[0.4, 0.35, 0.25]),
        }
    )


def by_day(rng: np.random.Generator, n_periods: int, rows: int) -> pd.DataFrame:
    days = pd.date_range("2026-11-01", periods=n_periods, freq="D")
    current = table(rng, n_periods * rows)
    current["created_at"] = np.repeat(days, rows)
    return current


def false_alarm_rates(
    n_periods: int, rows: int, alpha: float, against: Against, n_runs: int, seed: int
) -> tuple[float, float]:
    """Share of runs whose worst period is flagged, and share of flagged periods."""
    rng = np.random.default_rng(seed)
    thresholds = Thresholds(alpha=alpha)
    runs = periods = 0
    for _ in range(n_runs):
        res = compare_periods(
            table(rng, N_REFERENCE),
            by_day(rng, n_periods, rows),
            time_column="created_at",
            against=against,
            season=7 if against == "season" else None,
            thresholds=thresholds,
        )
        runs += res.status is not Status.OK
        periods += sum(p.status is not Status.OK for p in res.periods)
    return runs / n_runs, periods / (n_runs * n_periods)


def main() -> None:
    n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    print(f"{n_runs} runs, 6 columns, reference of {N_REFERENCE} rows")
    print("against    periods  rows  alpha     any period flagged  periods flagged")
    start = time.perf_counter()
    against: Against
    for against in ("reference", "previous", "season"):
        for n_periods in (1, 7, 30) if against != "season" else (30,):
            for rows in (200, 2_000):
                for alpha in sorted({0.01, 0.01 / n_periods}, reverse=True):
                    any_rate, period_rate = false_alarm_rates(
                        n_periods, rows, alpha, against, n_runs, seed=1
                    )
                    print(
                        f"{against:<9}  {n_periods:>7}  {rows:>4}  {alpha:<8.2g}  "
                        f"{any_rate:>18.1%}  {period_rate:>15.2%}"
                    )
    print(f"({time.perf_counter() - start:.0f} s)")


if __name__ == "__main__":
    main()
