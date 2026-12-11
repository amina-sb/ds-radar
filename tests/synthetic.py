"""A customer table and a copy of it with known, injected problems."""

from __future__ import annotations

import numpy as np
import pandas as pd

COUNTRIES = ["US", "GB", "DE", "FR", "CA", "IN", "BR", "JP"]
COUNTRY_P = [0.35, 0.12, 0.1, 0.08, 0.08, 0.12, 0.08, 0.07]


def customers(rng: np.random.Generator, n: int, first_id: int, start: str) -> pd.DataFrame:
    discount = rng.uniform(0, 0.3, n)
    discount[rng.random(n) < 0.01] = np.nan
    return pd.DataFrame(
        {
            "customer_id": [f"cus_{first_id + i:08d}" for i in range(n)],
            "signup_at": pd.Timestamp(start) + pd.to_timedelta(rng.uniform(0, 30 * 86_400, n), "s"),
            "age": rng.normal(38, 11, n).round(),
            "income": rng.lognormal(10.8, 0.6, n),
            "plan": rng.choice(["free", "pro", "team"], n, p=[0.68, 0.24, 0.08]),
            "country": rng.choice(COUNTRIES, n, p=COUNTRY_P),
            "n_orders": rng.poisson(3.2, n),
            "discount": discount,
            "device": rng.choice(["ios", "android", "web"], n, p=[0.4, 0.35, 0.25]),
            "score": rng.normal(0.0, 1.0, n),
            "legacy_flag": rng.random(n) < 0.1,
        }
    )


# column -> status compare() must assign with default thresholds
EXPECTED = {
    "age": "drift",  # mean +0.5 sd
    "plan": "drift",  # 6% of rows on a new "trial" plan
    "discount": "drift",  # missing 1% -> ~15%
    "device": "drift",  # collapsed to "web"
    "score": "warn",  # mean +0.4 sd: PSI and KS between their warn and drift levels
}


def drifted(rng: np.random.Generator, n: int, first_id: int, start: str) -> pd.DataFrame:
    """A later snapshot with the problems listed in ``EXPECTED``, 2% duplicated rows
    and ``legacy_flag`` dropped."""
    df = customers(rng, n, first_id, start)
    df["age"] = (df["age"] + 0.5 * 11).round()
    trial = rng.random(n) < 0.06
    df.loc[trial, "plan"] = "trial"
    df.loc[rng.random(n) < 0.14, "discount"] = np.nan
    df["device"] = "web"
    df["score"] += 0.4
    df = df.drop(columns="legacy_flag")
    dupes = df.sample(n=n // 49, random_state=0)
    return pd.concat([df, dupes], ignore_index=True)
