"""Generate the bundled example: two monthly extracts of a loan-applications table.

The reference extract is October's applications, the data a credit model was
trained on. The current extract is November's, after three upstream changes
that a scoring pipeline should catch:

* a second lending partner was onboarded, so the ``partner`` channel's share
  more than doubled, and the partner integration sends income in thousands,
  which piles ``annual_income`` up at the low end;
* the credit-bureau lookup timed out for a share of applications, so
  ``credit_score`` has many more blanks;
* a ``gig`` employment type was added to the application form;

and retries of a failed submission left duplicate application IDs. ``state``,
``loan_amount`` and ``term_months`` keep their distributions.

Usage::

    python examples/make_example.py [OUTPUT_DIR]   # default: examples/data

Only NumPy and pandas are needed. ``tests/test_example.py`` regenerates the
files and checks them against the committed ones.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

SEED = 20261101
N_ROWS = 3_000

STATES = ["CA", "TX", "NY", "FL", "IL", "PA", "OH", "GA", "NC", "MI"]
STATE_P = [0.2, 0.15, 0.12, 0.11, 0.08, 0.08, 0.07, 0.07, 0.06, 0.06]
EMPLOYMENT = ["salaried", "self_employed", "contract", "retired"]
EMPLOYMENT_P = [0.62, 0.18, 0.12, 0.08]
CHANNELS = ["web", "mobile", "branch", "partner"]
CHANNEL_P = [0.45, 0.30, 0.15, 0.10]


def _with_missing(rng: np.random.Generator, values: NDArray[np.float64], share: float) -> pd.Series:
    """Nullable integer column with a random ``share`` of values missing."""
    return pd.Series(np.where(rng.random(len(values)) < share, np.nan, values)).astype("Int64")


def _applications(rng: np.random.Generator, first_id: int, month: str) -> pd.DataFrame:
    n = N_ROWS
    start = pd.Timestamp(f"{month}-01")
    seconds = (start + pd.offsets.MonthEnd(0) - start).days * 86_400 + 86_399
    income = rng.lognormal(11.0, 0.5, n)
    score = rng.normal(690, 55, n).clip(300, 850)
    return pd.DataFrame(
        {
            "application_id": [f"app-{first_id + i:07d}" for i in range(n)],
            "submitted_at": start + pd.to_timedelta(np.sort(rng.integers(0, seconds, n)), "s"),
            "state": rng.choice(STATES, n, p=STATE_P),
            "channel": rng.choice(CHANNELS, n, p=CHANNEL_P),
            "employment_type": rng.choice(EMPLOYMENT, n, p=EMPLOYMENT_P),
            "annual_income": income.round(-2).astype(np.int64),
            "credit_score": _with_missing(rng, score.round(), 0.02),
            "loan_amount": ((rng.lognormal(9.6, 0.6, n) / 500).round() * 500 + 1_000).astype(
                np.int64
            ),
            "term_months": rng.choice([36, 60], n, p=[0.7, 0.3]),
        }
    )


def reference(rng: np.random.Generator) -> pd.DataFrame:
    return _applications(rng, 1, "2026-10")


def current(rng: np.random.Generator) -> pd.DataFrame:
    df = _applications(rng, 1 + N_ROWS, "2026-11")
    n = len(df)
    df["channel"] = rng.choice(CHANNELS, n, p=[0.34, 0.32, 0.12, 0.22])

    partner = df["channel"] == "partner"
    df.loc[partner, "annual_income"] = (df.loc[partner, "annual_income"] / 1_000).round()

    df.loc[rng.random(n) < 0.08, "credit_score"] = np.nan

    gig = rng.random(n) < 0.05
    df.loc[gig, "employment_type"] = "gig"

    retried = df.sample(n=45, random_state=SEED)
    df = pd.concat([df, retried]).sort_values("submitted_at", kind="stable")
    return df.reset_index(drop=True)


def write(out_dir: Path) -> list[Path]:
    rng = np.random.default_rng(SEED)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, frame in (("2026-10", reference(rng)), ("2026-11", current(rng))):
        path = out_dir / f"applications_{name}.csv"
        frame.to_csv(path, index=False, date_format="%Y-%m-%dT%H:%M:%S")
        paths.append(path)
    return paths


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data"
    for p in write(target):
        print(p)
