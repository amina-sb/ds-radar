"""compare() on generated snapshots where the right answer is known."""

import numpy as np
import pytest
from synthetic import EXPECTED, customers, drifted

from ds_radar import Status, compare

N = 20_000


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_unchanged_population_raises_nothing(seed: int) -> None:
    rng = np.random.default_rng(seed)
    ref = customers(rng, N, 0, "2026-10-01")
    cur = customers(rng, N, N, "2026-11-01")
    res = compare(ref, cur)
    assert res.flagged() == []
    assert res.status is Status.OK
    assert res.column("customer_id").skipped is not None
    assert res.column("signup_at").skipped == "datetime column"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_injected_problems_are_found_and_nothing_else(seed: int) -> None:
    rng = np.random.default_rng(seed)
    ref = customers(rng, N, 0, "2026-10-01")
    cur = drifted(rng, N, N, "2026-11-01")
    res = compare(ref, cur)

    statuses = {c.column: c.status.value for c in res.columns if c.status is not Status.OK}
    assert statuses == EXPECTED

    table = {f.check: f.status for f in res.table_findings}
    assert table["removed_column"] is Status.DRIFT
    assert table["duplicates"] is Status.DRIFT
    assert res.status is Status.DRIFT

    checks = {
        c.column: {f.check for f in c.findings if f.status is not Status.OK} for c in res.columns
    }
    assert checks["plan"] == {"psi", "new_categories"}
    assert checks["discount"] == {"missing"}
    assert "constant" in checks["device"]
    assert checks["age"] == {"psi", "ks"}


def test_overrides_silence_an_expected_change() -> None:
    # the age shift is a known seasonal effect: allow it, keep everything else
    rng = np.random.default_rng(3)
    ref = customers(rng, N, 0, "2026-10-01")
    cur = drifted(rng, N, N, "2026-11-01")
    res = compare(ref, cur, ignore=["customer_id"], overrides={"age": {"psi_drift": 1.0}})
    assert res.column("age").status is Status.DRIFT  # KS still at drift level
    res = compare(
        ref,
        cur,
        overrides={"age": {"psi_warn": 1.0, "psi_drift": 1.0, "ks_warn": 1.0, "ks_drift": 1.0}},
    )
    assert res.column("age").status is Status.OK
    assert set(res.flagged()) == set(EXPECTED) - {"age"}
