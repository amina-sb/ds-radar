"""AUC the classifier two-sample test reaches on changes of a known size.

The warn and drift levels of the multivariate check are AUC values. This
script measures the held-out AUC of :func:`domain_classifier_test` on

* a location shift of ``mu`` standard deviations in one of two standard normal
  columns, at the shifts where PSI reaches its warn and drift levels (0.316
  and 0.5, docs/design.md section 9), and
* a drop in the correlation of two standard normal columns from 0.5,

next to the Bayes-optimal AUC of the change: ``Phi(mu / sqrt(2))`` for the
shift, and a Monte Carlo estimate from the exact likelihood ratio of the two
bivariate normals for the correlation change. It prints
the mean AUC and the share of replications graded ``warn`` or worse and
``drift`` with the default thresholds, gated at the default ``alpha``. The
table in docs/design.md, section 10 comes from this script.

    python benchmarks/multivariate_thresholds.py --reps 100
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import stats

from ds_radar.compare import Thresholds
from ds_radar.multivariate import domain_classifier_test

Maker = Callable[[np.random.Generator, int], pd.DataFrame]


def shifted(mu: float) -> Maker:
    def make(rng: np.random.Generator, n: int) -> pd.DataFrame:
        return pd.DataFrame({"x": rng.normal(mu, size=n), "z": rng.normal(size=n)})

    return make


def correlated(rho: float) -> Maker:
    def make(rng: np.random.Generator, n: int) -> pd.DataFrame:
        x = rng.normal(size=n)
        y = rho * x + np.sqrt(1 - rho**2) * rng.normal(size=n)
        return pd.DataFrame({"x": x, "y": y})

    return make


def bayes_correlation(rho_ref: float, rho_cur: float, n: int = 400_000) -> float:
    """AUC of the log-likelihood ratio, the best possible score for this change."""
    rng = np.random.default_rng(7)
    ref = correlated(rho_ref)(rng, n).to_numpy()
    cur = correlated(rho_cur)(rng, n).to_numpy()
    sigma = [np.array([[1.0, r], [r, 1.0]]) for r in (rho_ref, rho_cur)]
    a = np.linalg.inv(sigma[1]) - np.linalg.inv(sigma[0])
    score = -0.5 * np.einsum("ij,jk,ik->i", np.r_[ref, cur], a, np.r_[ref, cur])
    is_cur = np.r_[np.zeros(n, dtype=bool), np.ones(n, dtype=bool)]
    ranks = stats.rankdata(score)
    return float((ranks[is_cur].sum() - n * (n + 1) / 2) / (n * n))


def run(reference: Maker, current: Maker, n: int, reps: int, t: Thresholds) -> tuple[float, ...]:
    rng = np.random.default_rng(2026)
    auc, p = np.empty(reps), np.empty(reps)
    for r in range(reps):
        res = domain_classifier_test(reference(rng, n), current(rng, n), n_repeats=1, seed=r)
        auc[r], p[r] = res.auc, res.p_value
    significant = p < t.alpha
    warn = np.mean(significant & (auc >= t.auc_warn))
    drift = np.mean(significant & (auc >= t.auc_drift))
    return float(auc.mean()), float(warn), float(drift)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reps", type=int, default=40)
    args = parser.parse_args()
    t = Thresholds()
    print(f"auc_warn={t.auc_warn}, auc_drift={t.auc_drift}, alpha={t.alpha}, {args.reps} reps")
    print("change                    bayes      n   mean AUC  >=warn  drift")
    cases: list[tuple[str, Maker, Maker, float]] = [
        ("none", shifted(0.0), shifted(0.0), 0.5),
        ("shift 0.316 (PSI 0.1)", shifted(0.0), shifted(0.316), stats.norm.cdf(0.316 / 2**0.5)),
        ("shift 0.5 (PSI 0.25)", shifted(0.0), shifted(0.5), stats.norm.cdf(0.5 / 2**0.5)),
        ("correlation 0.5 -> 0.3", correlated(0.5), correlated(0.3), bayes_correlation(0.5, 0.3)),
        ("correlation 0.5 -> 0.0", correlated(0.5), correlated(0.0), bayes_correlation(0.5, 0.0)),
    ]
    for name, ref, cur, bayes in cases:
        for n in (1_000, 5_000, 20_000):
            auc, warn, drift = run(ref, cur, n, args.reps, t)
            print(f"{name:<24}  {bayes:5.3f}  {n:>6}  {auc:8.3f}  {warn:6.2f}  {drift:5.2f}")


if __name__ == "__main__":
    main()
