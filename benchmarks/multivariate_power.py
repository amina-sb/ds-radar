"""Size and power of the classifier two-sample test on a correlation change.

Two standard normal columns with correlation ``rho_ref`` in the reference and
``rho_cur`` in the current snapshot, plus one unrelated column. The marginals
never change, so the univariate checks have no power by construction. Prints
the share of replications with p < alpha; the tables in docs/design.md,
section 10 come from this script.

    python benchmarks/multivariate_power.py --reps 500
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from ds_radar.multivariate import domain_classifier_test


def snapshot(rng: np.random.Generator, n: int, rho: float) -> pd.DataFrame:
    x = rng.normal(size=n)
    y = rho * x + np.sqrt(1 - rho**2) * rng.normal(size=n)
    return pd.DataFrame({"x": x, "y": y, "noise": rng.normal(size=n)})


def rejection_rate(n: int, rho_cur: float, reps: int, alphas: list[float]) -> list[float]:
    rng = np.random.default_rng(12345)
    p = np.array(
        [
            domain_classifier_test(
                snapshot(rng, n, 0.5), snapshot(rng, n, rho_cur), n_repeats=1, seed=r
            ).p_value
            for r in range(reps)
        ]
    )
    return [float(np.mean(p < a)) for a in alphas]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reps", type=int, default=200)
    args = parser.parse_args()
    alphas = [0.01, 0.05]
    print(f"rho_ref = 0.5, {args.reps} replications; share with p < {alphas}")
    for n in (1_000, 5_000):
        for rho_cur in (0.5, 0.4, 0.3, 0.2, 0.0):
            start = time.perf_counter()
            rates = rejection_rate(n, rho_cur, args.reps, alphas)
            per_run = (time.perf_counter() - start) / args.reps
            cells = "  ".join(f"{r:6.3f}" for r in rates)
            print(f"n={n:>5}  rho_cur={rho_cur:.1f}  {cells}  ({per_run:.2f} s per test)")


if __name__ == "__main__":
    main()
