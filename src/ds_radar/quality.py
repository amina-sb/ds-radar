"""Data-quality changes in one column between two snapshots."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats


def _rate_p_value(k_ref: int, n_ref: int, k_cur: int, n_cur: int) -> float:
    """Fisher exact p-value for ``k_ref / n_ref`` vs ``k_cur / n_cur``; 1 if neither has events."""
    if k_ref + k_cur == 0:
        return 1.0
    table = [[k_ref, n_ref - k_ref], [k_cur, n_cur - k_cur]]
    return float(stats.fisher_exact(table).pvalue)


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
    p = _rate_p_value(m_ref, len(ref), m_cur, len(cur))
    return MissingChange(len(ref), len(cur), m_ref, m_cur, p)


@dataclass(frozen=True)
class CardinalityChange:
    """Distinct values in each snapshot and the categories that appeared or vanished.

    ``new`` and ``vanished`` are ordered by frequency in the snapshot where
    they occur, most frequent first. ``new_share`` is the fraction of current
    non-missing rows that hold a category never seen in the reference.
    ``p_value`` is Fisher's exact test of that share against the reference's
    zero: a small reference can miss a rare category by chance, a large one
    cannot.
    """

    n_unique_reference: int
    n_unique_current: int
    new: list[object]
    vanished: list[object]
    new_share: float
    p_value: float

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
    n_ref, n_cur, n_new = int(ref.sum()), int(cur.sum()), int(new.sum())
    return CardinalityChange(
        n_unique_reference=len(ref),
        n_unique_current=len(cur),
        new=list(new.index),
        vanished=list(vanished.index),
        new_share=n_new / n_cur,
        p_value=_rate_p_value(0, n_ref, n_new, n_cur),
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


@dataclass(frozen=True)
class DuplicateChange:
    """Duplicate rows in each snapshot, over ``columns``.

    A duplicate is a row identical to an earlier row in the same snapshot, so
    three identical rows count as two duplicates. ``p_value`` is Fisher's
    exact test on the duplicate rate, as for :class:`MissingChange`.
    """

    columns: list[str]
    n_reference: int
    n_current: int
    duplicates_reference: int
    duplicates_current: int
    p_value: float

    @property
    def rate_reference(self) -> float:
        return self.duplicates_reference / self.n_reference

    @property
    def rate_current(self) -> float:
        return self.duplicates_current / self.n_current

    @property
    def delta(self) -> float:
        return self.rate_current - self.rate_reference


def duplicate_change(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    subset: Sequence[str] | None = None,
) -> DuplicateChange:
    """Compare the duplicate-row rate of two frames.

    ``subset`` restricts the comparison to key columns (duplicate keys are often
    the real problem even when other fields differ). By default all columns
    present in both frames are used, so an added or removed column does not
    make every row unique. Missing values compare equal to each other.
    """
    reference = reference.rename(columns=str)
    current = current.rename(columns=str)
    if reference.empty or current.empty:
        raise ValueError("both snapshots need at least one row")
    if subset is None:
        columns = [c for c in reference.columns if c in set(current.columns)]
    else:
        columns = [str(c) for c in subset]
        missing = [c for c in columns if c not in reference or c not in current]
        if missing:
            raise ValueError(f"subset columns not in both snapshots: {missing}")
    if not columns:
        raise ValueError("the snapshots have no columns in common")
    d_ref = int(reference.duplicated(subset=columns).sum())
    d_cur = int(current.duplicated(subset=columns).sum())
    return DuplicateChange(
        columns=columns,
        n_reference=len(reference),
        n_current=len(current),
        duplicates_reference=d_ref,
        duplicates_current=d_cur,
        p_value=_rate_p_value(d_ref, len(reference), d_cur, len(current)),
    )
