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


@dataclass(frozen=True)
class CardinalityChange:
    """Distinct values in each snapshot and the categories that appeared or vanished.

    ``new`` and ``vanished`` are ordered by frequency in the snapshot where
    they occur, most frequent first. ``new_share`` is the fraction of current
    non-missing rows that hold a category never seen in the reference.
    """

    n_unique_reference: int
    n_unique_current: int
    new: list[object]
    vanished: list[object]
    new_share: float

    @property
    def ratio(self) -> float:
        return self.n_unique_current / self.n_unique_reference


def cardinality_change(reference: ArrayLike, current: ArrayLike) -> CardinalityChange:
    """Compare the distinct non-missing values of a (categorical) column."""
    ref = pd.Series(reference).dropna().value_counts()
    cur = pd.Series(current).dropna().value_counts()
    if ref.empty or cur.empty:
        raise ValueError("both snapshots need at least one non-missing value")
    new = cur[~cur.index.isin(ref.index)]
    vanished = ref[~ref.index.isin(cur.index)]
    return CardinalityChange(
        n_unique_reference=len(ref),
        n_unique_current=len(cur),
        new=list(new.index),
        vanished=list(vanished.index),
        new_share=float(new.sum() / cur.sum()),
    )


@dataclass(frozen=True)
class ConstantChange:
    """Distinct values and the most frequent value's share in each snapshot.

    ``top_share_*`` is the share of non-missing rows that hold the most
    frequent value; it is ``nan`` when a snapshot has no non-missing values.
    A column with no non-missing values counts as constant.
    """

    n_unique_reference: int
    n_unique_current: int
    top_value_reference: object
    top_value_current: object
    top_share_reference: float
    top_share_current: float

    @property
    def constant_reference(self) -> bool:
        return self.n_unique_reference <= 1

    @property
    def constant_current(self) -> bool:
        return self.n_unique_current <= 1

    @property
    def became_constant(self) -> bool:
        """The column varied in the reference and holds at most one value now."""
        return self.constant_current and not self.constant_reference


def _top(values: ArrayLike) -> tuple[int, object, float]:
    counts = pd.Series(values).dropna().value_counts()
    if counts.empty:
        return 0, None, float("nan")
    return len(counts), counts.index[0], float(counts.iloc[0] / counts.sum())


def constant_change(reference: ArrayLike, current: ArrayLike) -> ConstantChange:
    """Check whether a column collapsed to a single value.

    Works for any column kind. A feature that used to vary and is now constant
    is usually a pipeline fault (a default filled in upstream, a join that
    stopped matching) rather than a change in the population.
    """
    n_ref, top_ref, share_ref = _top(reference)
    n_cur, top_cur, share_cur = _top(current)
    return ConstantChange(n_ref, n_cur, top_ref, top_cur, share_ref, share_cur)
