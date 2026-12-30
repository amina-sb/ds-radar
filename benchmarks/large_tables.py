"""Where the time goes when ``compare`` runs on large tables.

Builds a reference and a current table of ``N`` rows each with the column
types a typical event table has (floats, small integers, a low-cardinality
string, a boolean, a string identifier and a timestamp), times ``compare`` on
them and, with ``--profile``, prints the functions that take the most
cumulative time. The current table has a shifted float column and a new
category so that every check does real work.

Usage::

    python benchmarks/large_tables.py [N ...]          # default: 1e6 2e6 5e6
    python benchmarks/large_tables.py 2e6 --profile
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import time

import numpy as np
import pandas as pd

from ds_radar import compare


def table(rng: np.random.Generator, n: int, *, shifted: bool) -> pd.DataFrame:
    plans = ["free", "pro", "team", "trial"] if shifted else ["free", "pro", "team"]
    probs = [0.66, 0.24, 0.08, 0.02] if shifted else [0.68, 0.24, 0.08]
    amount = rng.lognormal(3.0, 1.0, n)
    amount[rng.random(n) < 0.02] = np.nan
    return pd.DataFrame(
        {
            "event_id": pd.Series(np.char.add("ev_", np.arange(n).astype("U9")), dtype=object),
            "ts": pd.Timestamp("2026-11-01") + pd.to_timedelta(np.arange(n) // 10, "s"),
            "amount": amount,
            "latency_ms": rng.gamma(2.0, 40.0, n) + (5.0 if shifted else 0.0),
            "score": rng.normal(0.0, 1.0, n),
            "n_items": rng.poisson(2.5, n),
            "plan": rng.choice(plans, n, p=probs),
            "country": rng.choice(["US", "GB", "DE", "FR", "IN", "BR"], n),
            "is_mobile": rng.random(n) < 0.55,
        }
    )


def timed(reference: pd.DataFrame, current: pd.DataFrame) -> float:
    start = time.perf_counter()
    compare(reference, current)
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sizes", nargs="*", type=float, default=[1e6, 2e6, 5e6])
    parser.add_argument("--profile", action="store_true", help="profile the largest size")
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    print(f"{'rows':>12}  {'compare (s)':>11}  {'s per 1M rows':>13}")
    for size in args.sizes:
        n = int(size)
        reference = table(rng, n, shifted=False)
        current = table(rng, n, shifted=True)
        seconds = timed(reference, current)
        print(f"{n:>12,}  {seconds:>11.2f}  {seconds / n * 1e6:>13.2f}")

    if args.profile:
        profiler = cProfile.Profile()
        profiler.enable()
        compare(reference, current)
        profiler.disable()
        pstats.Stats(profiler).sort_stats("cumulative").print_stats(args.top)


if __name__ == "__main__":
    main()
