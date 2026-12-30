"""Turn a reference and a current column into aligned counts.

Every drift metric in :mod:`ds_radar.metrics` compares two vectors of counts
over the same bins. Numeric columns are cut at quantiles of the *reference*
sample, so the reference is close to uniform across bins and the bins mean the
same thing in both snapshots. Categorical columns use one bin per category seen
in either snapshot. Missing values are dropped here; missing-value rates are a
separate data-quality check.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray


class ColumnKind(str, Enum):
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"


@dataclass(frozen=True)
class BinnedCounts:
    """Counts of a reference and a current sample over shared bins.

    ``labels`` describes each bin: the right edge of a numeric bin (the last
    bin's label is ``inf``) or the category value.
    """

    kind: ColumnKind
    labels: list[Any]
    reference: NDArray[np.int64]
    current: NDArray[np.int64]

    @property
    def n_reference(self) -> int:
        return int(self.reference.sum())

    @property
    def n_current(self) -> int:
        return int(self.current.sum())


def infer_kind(values: ArrayLike) -> ColumnKind:
    """Numeric for integer and float data, categorical for everything else.

    Booleans are categorical: two values do not have a meaningful quantile.
    """
    dtype = pd.Series(values).dtype
    if pd.api.types.is_bool_dtype(dtype) or not pd.api.types.is_numeric_dtype(dtype):
        return ColumnKind.CATEGORICAL
    return ColumnKind.NUMERIC


def _numeric(values: ArrayLike, name: str) -> NDArray[np.float64]:
    x = np.asarray(values, dtype=np.float64).ravel()
    x = x[~np.isnan(x)]
    if x.size == 0:
        raise ValueError(f"{name} has no non-missing values")
    return x


def quantile_edges(reference: ArrayLike, n_bins: int = 10) -> NDArray[np.float64]:
    """Interior bin edges at the ``1/n_bins, ..., (n_bins-1)/n_bins`` reference quantiles.

    Edges are observed reference values (inverted-CDF quantiles) and are
    deduplicated, so a column with heavy ties gets fewer, wider bins rather
    than empty ones. Bins are right-closed: ``(-inf, e1], (e1, e2], ..., (ek, inf)``.
    """
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    x = _numeric(reference, "reference")
    probs = np.arange(1, n_bins) / n_bins
    edges = np.quantile(x, probs, method="inverted_cdf")
    return np.unique(edges)


def bin_counts(values: ArrayLike, edges: ArrayLike) -> NDArray[np.int64]:
    """Counts of ``values`` in the right-closed bins defined by interior ``edges``."""
    x = _numeric(values, "values")
    e = np.asarray(edges, dtype=np.float64)
    idx = np.searchsorted(e, x, side="left")
    return np.bincount(idx, minlength=e.size + 1).astype(np.int64)


def bin_numeric(reference: ArrayLike, current: ArrayLike, n_bins: int = 10) -> BinnedCounts:
    edges = quantile_edges(reference, n_bins)
    return BinnedCounts(
        kind=ColumnKind.NUMERIC,
        labels=[*edges.tolist(), float("inf")],
        reference=bin_counts(reference, edges),
        current=bin_counts(current, edges),
    )


def value_counts(values: ArrayLike) -> pd.Series:
    """Counts of the distinct non-missing values, most frequent first.

    Only values that occur are counted, so the unused categories of a
    ``category`` dtype are left out (``Series.value_counts`` lists them with a
    count of zero). Ties keep the order in which the values first appear.
    """
    codes, uniques = pd.factorize(pd.Series(values), use_na_sentinel=True)
    counts = np.bincount(codes[codes >= 0], minlength=len(uniques))
    order = np.argsort(-counts, kind="stable")
    return pd.Series(counts[order], index=pd.Index(uniques).take(order), dtype=np.int64)


def bin_categorical(reference: ArrayLike, current: ArrayLike) -> BinnedCounts:
    """One bin per category in either sample.

    Reference categories come first, most frequent first; categories that only
    appear in the current sample follow in the same order.
    """
    return bin_categorical_from_counts(value_counts(reference), value_counts(current))


def bin_categorical_from_counts(ref: pd.Series, cur: pd.Series) -> BinnedCounts:
    """:func:`bin_categorical` from the :func:`value_counts` of each sample."""
    if ref.empty:
        raise ValueError("reference has no non-missing values")
    if cur.empty:
        raise ValueError("current has no non-missing values")
    labels = list(ref.index) + [c for c in cur.index if c not in ref.index]
    return BinnedCounts(
        kind=ColumnKind.CATEGORICAL,
        labels=labels,
        reference=np.asarray(ref.reindex(labels, fill_value=0), dtype=np.int64),
        current=np.asarray(cur.reindex(labels, fill_value=0), dtype=np.int64),
    )


def bin_columns(
    reference: ArrayLike,
    current: ArrayLike,
    *,
    kind: ColumnKind | str | None = None,
    n_bins: int = 10,
) -> BinnedCounts:
    """Bin two samples of one column; ``kind`` defaults to :func:`infer_kind` on the reference."""
    k = infer_kind(reference) if kind is None else ColumnKind(kind)
    if k is ColumnKind.NUMERIC:
        return bin_numeric(reference, current, n_bins)
    return bin_categorical(reference, current)
