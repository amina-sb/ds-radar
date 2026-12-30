"""Gate decisions of worst-of and weighted grading on a model's feature table.

A table of 20 numeric features with importances that fall off like
``1 / rank`` (the top three hold 51% of the total, the bottom ten 19%) is
compared with fresh samples in which nothing, or a chosen set of features,
moved. A shift of 1 sd is graded ``drift`` on its column, 0.4 sd ``warn``.
For each scenario the table gives how often the comparison is ``drift`` (the
default ``--fail-on drift`` gate fails) and how often it is at least ``warn``,
under worst-of grading, under weights equal to the importances and under
equal weights (``weights={}``). With nothing moved, small snapshots show the
false alarms of each grading.

Usage::

    python benchmarks/weighted_grading.py [N_RUNS]   # default: 200
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from ds_radar import Status, compare

N_FEATURES = 20
N_ROWS = 2_000
NAMES = [f"f{i:02d}" for i in range(N_FEATURES)]
_raw = 1 / np.arange(1, N_FEATURES + 1)
IMPORTANCE = dict(zip(NAMES, _raw / _raw.sum(), strict=True))

# label, rows per snapshot, moved features, shift in sd
SCENARIOS: list[tuple[str, int, list[str], float]] = [
    ("nothing moved", 200, [], 0.0),
    ("nothing moved", N_ROWS, [], 0.0),
    ("least important, 1 sd", N_ROWS, NAMES[-1:], 1.0),
    ("five least important, 1 sd", N_ROWS, NAMES[-5:], 1.0),
    ("most important, 1 sd", N_ROWS, NAMES[:1], 1.0),
    ("features 4-8, 1 sd", N_ROWS, NAMES[3:8], 1.0),
    ("top three, 0.4 sd", N_ROWS, NAMES[:3], 0.4),
]


def table(rng: np.random.Generator, n: int, shifted: list[str], shift: float) -> pd.DataFrame:
    df = pd.DataFrame({c: rng.normal(0.0, 1.0, n) for c in NAMES})
    for c in shifted:
        df[c] += shift
    return df


def rates(
    n: int, shifted: list[str], shift: float, n_runs: int, seed: int
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    modes: dict[str, dict[str, float] | None] = {
        "worst-of": None,
        "importance": IMPORTANCE,
        "equal": {},
    }
    drift = dict.fromkeys(modes, 0)
    flagged = dict.fromkeys(modes, 0)
    for _ in range(n_runs):
        ref, cur = table(rng, n, [], 0.0), table(rng, n, shifted, shift)
        base = compare(ref, cur)
        for name, weights in modes.items():
            res = base if weights is None else compare(ref, cur, weights=weights)
            drift[name] += res.status is Status.DRIFT
            flagged[name] += res.status is not Status.OK
    return {m: (drift[m] / n_runs, flagged[m] / n_runs) for m in modes}


def main() -> None:
    n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    top1, top3 = IMPORTANCE[NAMES[0]], sum(IMPORTANCE[c] for c in NAMES[:3])
    bottom10 = sum(IMPORTANCE[c] for c in NAMES[10:])
    print(f"{n_runs} runs, {N_FEATURES} features with importance 1/rank")
    print(f"top feature {top1:.1%}, top three {top3:.1%}, bottom ten {bottom10:.1%}")
    print("moved                         rows  importance  grading      drift  warn or drift")
    start = time.perf_counter()
    for label, n, shifted, shift in SCENARIOS:
        weight = sum(IMPORTANCE[c] for c in shifted)
        for mode, (drift, flagged) in rates(n, shifted, shift, n_runs, seed=1).items():
            print(
                f"{label:<28}  {n:>4}  {weight:>10.1%}  {mode:<10}  {drift:>6.1%}  {flagged:>13.1%}"
            )
    print(f"({time.perf_counter() - start:.0f} s)")


if __name__ == "__main__":
    main()
