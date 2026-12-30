"""Columns whose distribution should not be compared between snapshots.

Timestamps and identifiers change between snapshots by construction, so any
distribution check would grade them as drift. :func:`skip_reason` recognises
them from the reference snapshot alone; :func:`ds_radar.compare.compare` still
runs the missing-value and constant checks on them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ds_radar.binning import ColumnKind, value_counts

# A categorical column is treated as an identifier when at least this share of its
# reference values is distinct and it has at least ID_MIN_UNIQUE of them.
ID_UNIQUE_RATIO = 0.95
ID_MIN_UNIQUE = 50
# A numeric column is treated as an identifier when its reference values are at least
# ID_MIN_UNIQUE distinct integers that are sorted in row order or fill at least this
# share of the integers between their minimum and maximum.
ID_MIN_DENSITY = 0.9


def _numeric_identifier_reason(values: pd.Series) -> str | None:
    """Why ``values`` (non-missing) look like an integer key, if they do.

    Distinct integers alone are not enough: a whole-dollar amount over a few
    hundred rows is often all distinct. A key is also either written in the
    order it was assigned or, when shuffled, leaves few gaps; a feature is
    neither.
    """
    n = len(values)
    if n < ID_MIN_UNIQUE:
        return None
    x = values.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(x)) or not np.array_equal(x, np.round(x)):
        return None
    if np.unique(x).size != n:
        return None
    if values.is_monotonic_increasing or values.is_monotonic_decreasing:
        return "identifier-like: distinct integers in row order"
    density = n / (x.max() - x.min() + 1)
    if density >= ID_MIN_DENSITY:
        return f"identifier-like: distinct integers filling {density:.0%} of their range"
    return None


def skip_reason(
    ref: pd.Series,
    kind: ColumnKind,
    *,
    check_identifier: bool,
    counts: pd.Series | None = None,
) -> str | None:
    """Why the distribution of this column should not be compared, if it should not.

    Timestamps move forward between snapshots by construction, and identifiers
    are new in every batch, so both would always be graded as drift. A column
    whose kind was set explicitly is never treated as an identifier.
    ``counts``, the :func:`~ds_radar.binning.value_counts` of ``ref`` if
    already computed, saves hashing a categorical column again.
    """
    dtype = ref.dtype
    if (
        pd.api.types.is_datetime64_any_dtype(dtype)
        or pd.api.types.is_timedelta64_dtype(dtype)
        or isinstance(dtype, pd.PeriodDtype)
    ):
        return "datetime column"
    if check_identifier and kind is ColumnKind.CATEGORICAL:
        if counts is None:
            counts = value_counts(ref)
        n_unique, n = len(counts), int(counts.sum())
        if n_unique >= ID_MIN_UNIQUE and n_unique >= ID_UNIQUE_RATIO * n:
            return f"identifier-like: {n_unique / n:.0%} of reference values are distinct"
    if check_identifier and kind is ColumnKind.NUMERIC:
        return _numeric_identifier_reason(ref.dropna())
    return None
