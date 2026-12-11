"""Data-quality changes in one column between two snapshots."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats


@dataclass(frozen=True)
class MissingChange:
    """Missing-value rate in each snapshot and an exact test of the difference.

    ``p_value`` is from Fisher's exact test on the 2 x 2 table of
    (missing, present) counts, so it is valid for small snapshots and for
    columns with no missing values at all in the reference.
    """

    n_reference: int
    n_current: int
    missing_reference: int
    missing_current: int
    p_value: float

    @property
    def rate_reference(self) -> float:
        return self.missing_reference / self.n_reference

    @property
    def rate_current(self) -> float:
        return self.missing_current / self.n_current

    @property
    def delta(self) -> float:
        """Change in the missing rate, in absolute terms (0.05 = five percentage points)."""
        return self.rate_current - self.rate_reference


def missing_change(reference: ArrayLike, current: ArrayLike) -> MissingChange:
    """Compare the share of missing values (``None``, ``NaN``, ``NaT``, ``pd.NA``)."""
    ref = pd.Series(reference)
    cur = pd.Series(current)
    if ref.empty or cur.empty:
        raise ValueError("both snapshots need at least one row")
    m_ref, m_cur = int(ref.isna().sum()), int(cur.isna().sum())
    table = [[m_ref, len(ref) - m_ref], [m_cur, len(cur) - m_cur]]
    p = 1.0 if m_ref + m_cur == 0 else float(stats.fisher_exact(table).pvalue)
    return MissingChange(len(ref), len(cur), m_ref, m_cur, p)
