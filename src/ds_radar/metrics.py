"""Two-sample drift metrics for a single column.

Each metric has a ``*_from_counts`` form that works on aligned counts (see
:mod:`ds_radar.binning`) and a value-level form that bins raw samples first.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from ds_radar.binning import ColumnKind, bin_columns, infer_kind

DEFAULT_EPS = 1e-4


@dataclass(frozen=True)
class DriftResult:
    """One drift statistic for one column.

    ``p_value`` is ``None`` for divergence measures that are not tests.
    ``effect_size`` is a sample-size-free companion of a test statistic
    (Cramer's V for the chi-square test); ``None`` when not applicable.
    """

    metric: str
    statistic: float
    n_reference: int
    n_current: int
    p_value: float | None = None
    effect_size: float | None = None


def _aligned(reference: ArrayLike, current: ArrayLike) -> tuple[NDArray[np.float64], ...]:
    e = np.asarray(reference, dtype=np.float64).ravel()
    a = np.asarray(current, dtype=np.float64).ravel()
    if e.shape != a.shape:
        raise ValueError(f"count vectors differ in length: {e.size} vs {a.size}")
    if e.size == 0:
        raise ValueError("count vectors are empty")
    if (e < 0).any() or (a < 0).any():
        raise ValueError("counts must be non-negative")
    if e.sum() == 0 or a.sum() == 0:
        raise ValueError("count vectors must have a positive total")
    return e, a


def _smoothed_proportions(counts: NDArray[np.float64], eps: float) -> NDArray[np.float64]:
    p = counts / counts.sum()
    return (p + eps) / (1.0 + eps * p.size)


def psi_from_counts(reference: ArrayLike, current: ArrayLike, *, eps: float = DEFAULT_EPS) -> float:
    """Population stability index of two count vectors over the same bins.

    ``PSI = sum_i (a_i - e_i) * ln(a_i / e_i)`` with ``e`` and ``a`` the
    reference and current proportions. ``eps`` is added to every proportion
    (then renormalised) so that empty bins give a large but finite term.
    PSI is symmetric in its two arguments.
    """
    if eps <= 0:
        raise ValueError("eps must be positive")
    e, a = _aligned(reference, current)
    pe = _smoothed_proportions(e, eps)
    pa = _smoothed_proportions(a, eps)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def psi(
    reference: ArrayLike,
    current: ArrayLike,
    *,
    kind: ColumnKind | str | None = None,
    n_bins: int = 10,
    eps: float = DEFAULT_EPS,
) -> DriftResult:
    """Population stability index of a column, binned by :func:`ds_radar.binning.bin_columns`.

    Rule of thumb: below 0.1 stable, 0.1-0.25 moderate shift, above 0.25 a
    significant shift. The value depends on the binning, so compare PSI only
    across runs that use the same ``n_bins``.
    """
    b = bin_columns(reference, current, kind=kind, n_bins=n_bins)
    return DriftResult(
        metric="psi",
        statistic=psi_from_counts(b.reference, b.current, eps=eps),
        n_reference=b.n_reference,
        n_current=b.n_current,
    )


def js_distance_from_counts(reference: ArrayLike, current: ArrayLike) -> float:
    """Jensen-Shannon distance (base 2) of two count vectors, in ``[0, 1]``.

    The square root of the Jensen-Shannon divergence, which makes it a metric.
    It is 0 for identical distributions and 1 for distributions with disjoint
    support. Unlike PSI it needs no smoothing: empty bins contribute nothing.
    """
    e, a = _aligned(reference, current)
    p = e / e.sum()
    q = a / a.sum()
    m = 0.5 * (p + q)

    def kl_to_m(x: NDArray[np.float64]) -> float:
        nz = x > 0
        return float(np.sum(x[nz] * np.log2(x[nz] / m[nz])))

    divergence = 0.5 * kl_to_m(p) + 0.5 * kl_to_m(q)
    return float(np.sqrt(min(max(divergence, 0.0), 1.0)))


def js_distance(
    reference: ArrayLike,
    current: ArrayLike,
    *,
    kind: ColumnKind | str | None = None,
    n_bins: int = 10,
) -> DriftResult:
    """Jensen-Shannon distance of a column, binned like :func:`psi`."""
    b = bin_columns(reference, current, kind=kind, n_bins=n_bins)
    return DriftResult(
        metric="js_distance",
        statistic=js_distance_from_counts(b.reference, b.current),
        n_reference=b.n_reference,
        n_current=b.n_current,
    )


# SciPy's ks_2samp computes the exact p-value up to this many values per sample
# and the asymptotic one above it.
KS_EXACT_MAX_N = 10_000


def _sorted(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return x if bool(np.all(x[:-1] <= x[1:])) else np.sort(x)


def ks_statistic_sorted(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """``sup |F_x - F_y|`` of two sorted samples without missing values.

    Both empirical CDFs are step functions that only change at sample values,
    so the supremum is reached at one of them. A stable sort of the two
    concatenated runs is a single merge (Timsort finds the runs), and a
    running count of the values taken from ``x`` gives both CDFs at every
    pooled value; within a run of equal values only the last position counts.
    """
    n, m = x.size, y.size
    pooled = np.concatenate((x, y))
    order = np.argsort(pooled, kind="stable")
    merged = pooled[order]
    from_x = np.cumsum(order < n)
    from_y = np.arange(1, n + m + 1) - from_x
    last = np.append(merged[1:] != merged[:-1], True)
    return float(np.abs(from_x[last] / n - from_y[last] / m).max())


def ks_test(reference: ArrayLike, current: ArrayLike) -> DriftResult:
    """Two-sample Kolmogorov-Smirnov test on a numeric column (missing values dropped).

    The statistic is the largest gap between the two empirical CDFs. It needs
    no binning, but with large samples the p-value flags differences far too
    small to matter, so gate on the statistic rather than on the p-value.

    Above ``KS_EXACT_MAX_N`` values in either sample the p-value is Smirnov's
    asymptotic one, as in ``scipy.stats.ks_2samp``, and the statistic is
    computed here without ranking the pooled sample; sorted input (what
    :func:`~ds_radar.compare.compare` passes) is not sorted again.
    """
    if infer_kind(reference) is not ColumnKind.NUMERIC:
        raise ValueError("the KS test needs a numeric column")
    x = np.asarray(reference, dtype=np.float64).ravel()
    y = np.asarray(current, dtype=np.float64).ravel()
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    if x.size == 0 or y.size == 0:
        raise ValueError("both samples need at least one non-missing value")
    if max(x.size, y.size) > KS_EXACT_MAX_N:
        d = ks_statistic_sorted(_sorted(x), _sorted(y))
        en = x.size * y.size / (x.size + y.size)
        p = float(np.clip(stats.kstwo.sf(d, np.round(en)), 0.0, 1.0))
        return DriftResult("ks", d, int(x.size), int(y.size), p_value=p)
    with warnings.catch_warnings():
        # Near-identical samples of equal size (a period against the previous
        # one) can make SciPy's exact p-value fail; it then uses the asymptotic
        # one, close to 1 in that case, and warns. The fallback is fine.
        warnings.filterwarnings(
            "ignore", "ks_2samp: Exact calculation unsuccessful", RuntimeWarning
        )
        res = stats.ks_2samp(x, y)
    return DriftResult(
        metric="ks",
        statistic=float(res.statistic),
        n_reference=int(x.size),
        n_current=int(y.size),
        p_value=float(res.pvalue),
    )


def pool_sparse_bins(
    reference: ArrayLike, current: ArrayLike, *, min_expected: float = 5.0
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Merge bins whose expected count under homogeneity is below ``min_expected``.

    Expected counts are ``row_total * column_total / n`` for the 2 x k table
    with the two samples as rows. All sparse bins go into one pooled bin,
    appended last; it is kept even if it is still sparse, because dropping it
    would discard observations.
    """
    e, a = _aligned(reference, current)
    col = e + a
    expected_min = col * min(e.sum(), a.sum()) / col.sum()
    sparse = expected_min < min_expected
    if sparse.sum() <= 1:
        return e, a
    keep = ~sparse
    return (
        np.append(e[keep], e[sparse].sum()),
        np.append(a[keep], a[sparse].sum()),
    )


def chi_square_from_counts(
    reference: ArrayLike, current: ArrayLike, *, min_expected: float = 5.0
) -> DriftResult:
    """Chi-square test of homogeneity for two count vectors, with Cramer's V.

    Sparse bins are pooled first (:func:`pool_sparse_bins`). No continuity
    correction is applied. If fewer than two non-empty bins remain the samples
    cannot be told apart and the result is statistic 0, p-value 1.
    """
    e, a = pool_sparse_bins(reference, current, min_expected=min_expected)
    nonempty = (e + a) > 0
    e, a = e[nonempty], a[nonempty]
    n = int(e.sum() + a.sum())
    if e.size < 2:
        chi2, p = 0.0, 1.0
    else:
        res = stats.chi2_contingency(np.vstack([e, a]), correction=False)
        chi2, p = float(res.statistic), float(res.pvalue)
    return DriftResult(
        metric="chi_square",
        statistic=chi2,
        n_reference=int(e.sum()),
        n_current=int(a.sum()),
        p_value=p,
        effect_size=float(np.sqrt(chi2 / n)),
    )


def chi_square_test(
    reference: ArrayLike,
    current: ArrayLike,
    *,
    kind: ColumnKind | str | None = None,
    n_bins: int = 10,
    min_expected: float = 5.0,
) -> DriftResult:
    """Chi-square test of homogeneity on a column's bins (categories or quantile bins).

    ``effect_size`` is Cramer's V, ``sqrt(chi2 / n)`` for a 2 x k table: 0
    when the two samples have identical proportions, 1 when no bin is shared.
    """
    b = bin_columns(reference, current, kind=kind, n_bins=n_bins)
    return chi_square_from_counts(b.reference, b.current, min_expected=min_expected)
