"""Data-quality changes in one column between two snapshots."""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import special, stats

from ds_radar.binning import value_counts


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

    ``n_new`` and ``n_vanished`` count all such categories. They differ from
    the lengths of the lists only when the lists hold just the first values,
    as in a report read back from JSON (``new_total`` / ``vanished_total``).
    """

    n_unique_reference: int
    n_unique_current: int
    new: list[object]
    vanished: list[object]
    new_share: float
    p_value: float
    new_total: int | None = None
    vanished_total: int | None = None

    @property
    def n_new(self) -> int:
        return len(self.new) if self.new_total is None else self.new_total

    @property
    def n_vanished(self) -> int:
        return len(self.vanished) if self.vanished_total is None else self.vanished_total

    @property
    def ratio(self) -> float:
        return self.n_unique_current / self.n_unique_reference


def cardinality_change(reference: ArrayLike, current: ArrayLike) -> CardinalityChange:
    """Compare the distinct non-missing values of a (categorical) column."""
    return cardinality_change_from_counts(value_counts(reference), value_counts(current))


def cardinality_change_from_counts(ref: pd.Series, cur: pd.Series) -> CardinalityChange:
    """:func:`cardinality_change` from the ``value_counts`` of each snapshot."""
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


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -np.inf
    return float(special.gammaln(n + 1) - special.gammaln(k + 1) - special.gammaln(n - k + 1))


def max_range_trim(n_reference: int) -> int:
    """Largest trim that keeps the lower bound at or below the upper one."""
    return max(0, (n_reference - 1) // 2)


def outside_range_p_value(k: int, n_reference: int, n_current: int, trim: int = 0) -> float:
    """P(at least ``k`` of ``n_current`` values fall outside the range of ``n_reference``)
    when all values are exchangeable draws from one continuous distribution.

    The range runs from the ``(trim + 1)``-th smallest to the ``(trim + 1)``-th
    largest reference value. The reference values take ``n`` of the
    ``N = n + m`` ranks of the pooled sample uniformly at random, and a
    current value is outside the range exactly when its rank is below the
    ``r``-th reference rank from either end, ``r = trim + 1``. Counting the
    rank sets gives

        P(K = j) = C(j + 2r - 1, 2r - 1) C(N - 2r - j, n - 2r) / C(N, n),

    the law of the number of current values ranked before the ``2r``-th
    reference value, so ``K >= k`` exactly when the first ``k + 2r - 1``
    ranks hold at most ``2r - 1`` reference values: a hypergeometric tail.
    For ``trim=0`` this is
    ``[(k + 1) C(N - 1 - k, n - 1) + C(N - 1 - k, n)] / C(N, n)``.

    No distributional assumption is needed beyond exchangeability. Ties (any
    discrete column) can only keep values inside the range, so the test is
    conservative for them.
    """
    n, m = n_reference, n_current
    if n < 1 or m < 1:
        raise ValueError("both snapshots need at least one value")
    if not 0 <= k <= m:
        raise ValueError(f"k must be in [0, {m}], got {k}")
    if isinstance(trim, bool) or not isinstance(trim, (int, np.integer)):
        raise ValueError(f"trim must be an integer, got {trim!r}")
    if not 0 <= trim <= max_range_trim(n):
        raise ValueError(f"trim must be in [0, {max_range_trim(n)}] for {n} values, got {trim}")
    if k == 0:
        return 1.0
    total, held = n + m, 2 * trim + 1
    draws = k + held
    terms = [_log_comb(n, i) + _log_comb(m, draws - i) for i in range(min(held, n) + 1)]
    log_tail = special.logsumexp(terms) - _log_comb(total, draws)
    return float(min(1.0, np.exp(log_tail)))


@dataclass(frozen=True)
class RangeChange:
    """Current values outside the range the reference covered.

    ``below`` and ``above`` count non-missing current values strictly below
    the lower and above the upper bound of the range: the reference minimum
    and maximum, or with ``trim`` the ``(trim + 1)``-th smallest and largest
    reference values, so that ``trim`` stray values at either end of the
    reference do not widen it. ``p_value`` is :func:`outside_range_p_value`:
    under no change, ``m`` new draws land outside the range of ``n`` old ones
    about ``2m / (n + 1)`` times (``2m (trim + 1) / (n + 1)`` with a trim), so
    a small reference leaves room by chance and a large one does not.
    """

    n_reference: int
    n_current: int
    reference_min: float
    reference_max: float
    current_min: float
    current_max: float
    below: int
    above: int
    p_value: float
    trim: int = 0
    lower: float = math.nan
    upper: float = math.nan

    def __post_init__(self) -> None:
        # Bounds left out are the reference extremes (no trim); the values
        # themselves are never NaN, since missing values are dropped first.
        if math.isnan(self.lower):
            object.__setattr__(self, "lower", self.reference_min)
        if math.isnan(self.upper):
            object.__setattr__(self, "upper", self.reference_max)

    @property
    def share_below(self) -> float:
        return self.below / self.n_current

    @property
    def share_above(self) -> float:
        return self.above / self.n_current

    @property
    def share(self) -> float:
        """Share of non-missing current values outside the reference range."""
        return (self.below + self.above) / self.n_current


def range_change(reference: ArrayLike, current: ArrayLike, trim: int = 0) -> RangeChange:
    """Compare a numeric column's current values with the range of its reference.

    A unit error or a broken scaling step in a few percent of rows moves
    those rows far outside the reference range but shifts little of the
    distribution's mass, so PSI and KS stay low. This check measures it
    directly. Infinite values are ordinary extreme values here.

    ``trim`` leaves out that many of the smallest and of the largest
    reference values when taking the range, so a few stray values in the
    reference do not mask everything up to them. It is lowered to
    ``(n - 1) // 2`` for a reference of ``n`` values, where the two bounds
    meet; :attr:`RangeChange.trim` is the trim used.
    """
    if isinstance(trim, bool) or not isinstance(trim, (int, np.integer)) or trim < 0:
        raise ValueError(f"trim must be a non-negative integer, got {trim!r}")
    ref = pd.Series(reference).dropna().to_numpy(dtype=float)
    cur = pd.Series(current).dropna().to_numpy(dtype=float)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("both snapshots need at least one non-missing value")
    trim = min(int(trim), max_range_trim(ref.size))
    if trim:
        part = np.partition(ref, (trim, ref.size - 1 - trim))
        lo, hi = float(part[trim]), float(part[ref.size - 1 - trim])
    else:
        lo, hi = float(ref.min()), float(ref.max())
    below, above = int((cur < lo).sum()), int((cur > hi).sum())
    return RangeChange(
        n_reference=ref.size,
        n_current=cur.size,
        reference_min=float(ref.min()),
        reference_max=float(ref.max()),
        current_min=float(cur.min()),
        current_max=float(cur.max()),
        below=below,
        above=above,
        p_value=outside_range_p_value(below + above, ref.size, cur.size, trim),
        trim=trim,
        lower=lo,
        upper=hi,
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


def _top_of_counts(counts: pd.Series) -> tuple[int, object, float]:
    if counts.empty:
        return 0, None, float("nan")
    return len(counts), counts.index[0], float(counts.iloc[0] / counts.sum())


def _top_of_sorted(x: NDArray[Any]) -> tuple[int, object, float]:
    """Distinct values and the longest run of a sorted array without missing values.

    Sorting a numeric column is an order of magnitude faster than hashing it,
    and a column of distinct floats is the worst case for a hash table.
    """
    if x.size == 0:
        return 0, None, float("nan")
    starts = np.flatnonzero(np.r_[True, x[1:] != x[:-1]])
    runs = np.diff(np.r_[starts, x.size])
    i = int(np.argmax(runs))
    return starts.size, x[starts[i]].item(), float(runs[i] / x.size)


def sorts_natively(dtype: Any) -> bool:
    """Whether the constant check sorts a column of this dtype instead of hashing it."""
    return pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)


def sorted_values(values: pd.Series) -> NDArray[Any]:
    """The non-missing values of a numeric column, sorted, in their own dtype.

    Converting the result to float64 keeps it sorted, so the drift checks can
    reuse it; the constant check needs the original dtype for its top value.
    """
    return np.sort(values.dropna().to_numpy())


def _top(values: ArrayLike) -> tuple[int, object, float]:
    s = pd.Series(values)
    if sorts_natively(s.dtype):
        return _top_of_sorted(sorted_values(s))
    return _top_of_counts(value_counts(s))


def constant_change(reference: ArrayLike, current: ArrayLike) -> ConstantChange:
    """Check whether a column collapsed to a single value.

    Works for any column kind. A feature that used to vary and is now constant
    is usually a pipeline fault (a default filled in upstream, a join that
    stopped matching) rather than a change in the population. When several
    values are the most frequent, the top value of a numeric column is the
    smallest of them and that of any other column the first to appear.
    """
    n_ref, top_ref, share_ref = _top(reference)
    n_cur, top_cur, share_cur = _top(current)
    return ConstantChange(n_ref, n_cur, top_ref, top_cur, share_ref, share_cur)


def constant_change_from_counts(ref: pd.Series, cur: pd.Series) -> ConstantChange:
    """:func:`constant_change` from the ``value_counts`` of each snapshot."""
    n_ref, top_ref, share_ref = _top_of_counts(ref)
    n_cur, top_cur, share_cur = _top_of_counts(cur)
    return ConstantChange(n_ref, n_cur, top_ref, top_cur, share_ref, share_cur)


def constant_change_from_sorted(ref: NDArray[Any], cur: NDArray[Any]) -> ConstantChange:
    """:func:`constant_change` from the :func:`sorted_values` of each snapshot."""
    n_ref, top_ref, share_ref = _top_of_sorted(ref)
    n_cur, top_cur, share_cur = _top_of_sorted(cur)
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


def _count_duplicates(frame: pd.DataFrame, columns: list[str], unique: Collection[str]) -> int:
    if not set(columns).isdisjoint(unique):
        return 0
    return int(frame.duplicated(subset=columns).sum())


def duplicate_change(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    subset: Sequence[str] | None = None,
    unique_reference: Collection[str] = (),
    unique_current: Collection[str] = (),
) -> DuplicateChange:
    """Compare the duplicate-row rate of two frames.

    ``subset`` restricts the comparison to key columns (duplicate keys are often
    the real problem even when other fields differ). By default all columns
    present in both frames are used, so an added or removed column does not
    make every row unique. Missing values compare equal to each other.

    ``unique_reference`` and ``unique_current`` name columns already known to
    hold a distinct, non-missing value in every row of that frame. A frame
    with one of them among the compared columns has no duplicate rows, so its
    rows are not hashed; on a table with an identifier column that is most
    of the cost.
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
    d_ref = _count_duplicates(reference, columns, unique_reference)
    d_cur = _count_duplicates(current, columns, unique_current)
    return DuplicateChange(
        columns=columns,
        n_reference=len(reference),
        n_current=len(current),
        duplicates_reference=d_ref,
        duplicates_current=d_cur,
        p_value=_rate_p_value(d_ref, len(reference), d_cur, len(current)),
    )
