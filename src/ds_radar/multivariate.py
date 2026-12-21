"""Multivariate drift: can a classifier tell the two snapshots apart?

Every check in :func:`ds_radar.compare.compare` looks at one column at a time,
so a change in how columns relate to each other (two columns that used to be
correlated and no longer are) passes unnoticed while every marginal stays put.
The classifier two-sample test (Friedman 2003; Lopez-Paz & Oquab 2017) asks
the joint question directly: a model is trained on half of the rows to predict
which snapshot a row came from, and the other half measures how well it
separates them (ROC AUC).

The held-out half is what makes the test exact. The model is fixed before it
sees those rows, so if both snapshots come from the same distribution its
scores for held-out reference and current rows are exchangeable, and the AUC
is the Mann-Whitney statistic ``U / (n_ref n_cur)`` with its usual null
distribution. No permutation of the training step is needed.

The model is scikit-learn's histogram gradient boosting, an optional
dependency (``pip install "ds-radar[multivariate]"``): it needs no scaling,
handles missing values and categorical codes natively, and finds interactions
without being told where to look.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

from ds_radar.binning import ColumnKind, infer_kind
from ds_radar.skip import skip_reason

# Categorical columns keep their most frequent categories (over both snapshots)
# as separate codes and pool the rest into one, so a free-text column does not
# give the model thousands of one-row categories.
MAX_CATEGORIES = 64
MIN_ROWS = 50


@dataclass(frozen=True)
class DomainClassifierResult:
    """Outcome of :func:`domain_classifier_test`.

    ``auc`` is the held-out ROC AUC of the classifier with current rows as the
    positive class: 0.5 means the snapshots cannot be told apart, 1.0 that
    every current row scores above every reference row. ``p_value`` is the
    one-sided Mann-Whitney p-value of the held-out scores. ``importance`` maps
    each column to the mean drop in held-out AUC when that column is shuffled
    across the held-out rows; columns that only matter together each show the
    drop of breaking the pair.
    """

    auc: float
    p_value: float
    columns: list[str]
    importance: dict[str, float]
    n_train: int
    n_test: int


def default_columns(reference: pd.DataFrame, current: pd.DataFrame) -> list[str]:
    """Shared columns that :func:`compare` would compare: no timestamps or
    identifiers, and the same kind (numeric or categorical) in both snapshots.

    A timestamp or a key separates two batches perfectly by construction and
    would make every comparison look like drift.
    """
    out = []
    for c in reference.columns:
        if c not in current.columns:
            continue
        kind = infer_kind(reference[c])
        if kind is not infer_kind(current[c]):
            continue
        if skip_reason(reference[c], kind, check_identifier=True) is None:
            out.append(c)
    return out


def _encode(ref: pd.Series, cur: pd.Series, kind: ColumnKind) -> tuple[NDArray[np.float64], bool]:
    """Both snapshots of one column as floats, and whether the codes are categories."""
    both = pd.concat([ref, cur], ignore_index=True)
    if kind is ColumnKind.NUMERIC:
        x = both.to_numpy(dtype=np.float64, na_value=np.nan)
        big = np.finfo(np.float64).max
        return np.nan_to_num(x, nan=np.nan, posinf=big, neginf=-big), False
    missing = both.isna().to_numpy()
    text = both.astype(str)
    top = text[~missing].value_counts().index[: MAX_CATEGORIES - 1]
    codes = text.map({v: float(i) for i, v in enumerate(top)})
    pooled = codes.fillna(float(MAX_CATEGORIES - 1)).to_numpy(dtype=np.float64)
    return np.where(missing, np.nan, pooled), True


def _auc(scores: NDArray[np.float64], is_current: NDArray[np.bool_]) -> float:
    """ROC AUC from midranks; ties count one half."""
    ranks = stats.rankdata(scores)
    n_cur = int(is_current.sum())
    n_ref = is_current.size - n_cur
    u = ranks[is_current].sum() - n_cur * (n_cur + 1) / 2
    return float(u / (n_cur * n_ref))


def _split(n: int, test_size: float, rng: np.random.Generator) -> tuple[NDArray[Any], ...]:
    order = rng.permutation(n)
    n_test = int(round(n * test_size))
    return order[n_test:], order[:n_test]


def domain_classifier_test(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    kinds: Mapping[str, ColumnKind | str] | None = None,
    max_rows: int = 20_000,
    test_size: float = 0.5,
    n_repeats: int = 5,
    seed: int = 0,
) -> DomainClassifierResult:
    """Test whether the joint distribution of ``columns`` differs between snapshots.

    ``columns`` defaults to :func:`default_columns`. ``kinds`` sets how a
    column is encoded, as in :func:`~ds_radar.compare.compare`: a numeric code
    column given as categorical gets one code per value instead of thresholds
    on its numbers. Other columns are encoded by their inferred kind. Each snapshot is randomly
    cut to at most ``max_rows`` rows, then split into a training and a
    held-out part (``test_size`` of the rows) separately, so both parts keep
    the snapshots' proportions. ``n_repeats`` shuffles per column are averaged
    for ``importance``. Results are reproducible for a given ``seed``.
    """
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            'domain_classifier_test needs scikit-learn: pip install "ds-radar[multivariate]"'
        ) from exc

    if not 0 < test_size < 1:
        raise ValueError("test_size must be in (0, 1)")
    if max_rows < MIN_ROWS:
        raise ValueError(f"max_rows must be at least {MIN_ROWS}")
    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1")
    reference = reference.rename(columns=str)
    current = current.rename(columns=str)
    cols = default_columns(reference, current) if columns is None else [str(c) for c in columns]
    if not cols:
        raise ValueError("no columns to compare")
    missing_cols = sorted(set(cols) - (set(reference.columns) & set(current.columns)))
    if missing_cols:
        raise ValueError(f"column(s) not in both snapshots: {missing_cols}")
    if min(len(reference), len(current)) < MIN_ROWS:
        raise ValueError(f"each snapshot needs at least {MIN_ROWS} rows")

    rng = np.random.default_rng(seed)
    ref = reference.sample(n=min(len(reference), max_rows), random_state=rng)
    cur = current.sample(n=min(len(current), max_rows), random_state=rng)
    forced = {str(c): ColumnKind(k) for c, k in (kinds or {}).items()}
    encoded = [_encode(ref[c], cur[c], forced.get(c) or infer_kind(ref[c])) for c in cols]
    x = np.column_stack([e[0] for e in encoded])
    categorical = np.array([e[1] for e in encoded])
    y = np.r_[np.zeros(len(ref), dtype=bool), np.ones(len(cur), dtype=bool)]

    train_ref, test_ref = _split(len(ref), test_size, rng)
    train_cur, test_cur = _split(len(cur), test_size, rng)
    train = np.r_[train_ref, len(ref) + train_cur]
    test = np.r_[test_ref, len(ref) + test_cur]

    model = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=15,
        early_stopping=False,
        categorical_features=categorical,
        class_weight="balanced",
        random_state=seed,
    )
    model.fit(x[train], y[train])
    x_test, y_test = x[test], y[test]
    scores = model.predict_proba(x_test)[:, 1]
    auc = _auc(scores, y_test)
    p_value = float(
        stats.mannwhitneyu(scores[y_test], scores[~y_test], alternative="greater").pvalue
    )

    importance = {}
    for j, c in enumerate(cols):
        drops = []
        for _ in range(n_repeats):
            shuffled = x_test.copy()
            shuffled[:, j] = rng.permutation(shuffled[:, j])
            drops.append(auc - _auc(model.predict_proba(shuffled)[:, 1], y_test))
        importance[c] = float(np.mean(drops))
    return DomainClassifierResult(auc, p_value, cols, importance, len(train), len(test))
