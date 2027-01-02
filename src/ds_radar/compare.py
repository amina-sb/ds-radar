"""Compare two snapshots of a table and grade every finding.

:func:`compare` runs the schema diff, the table-level duplicate check and, for
each column the snapshots share, the drift metrics and quality checks of
:mod:`ds_radar.metrics` and :mod:`ds_radar.quality`. Each check becomes a
:class:`Finding` graded ``ok``, ``warn`` or ``drift``; a column's status is its
worst finding and the comparison's status is the worst overall.

With ``weights`` the comparison is graded on importance instead: a
``weighted_drift`` table finding grades the share of the total column weight
that sits on drifted (or flagged) columns, and the comparison's status is the
worst table finding, so a column gates only through its weight.

With ``multivariate=True`` it also runs the classifier two-sample test of
:mod:`ds_radar.multivariate` on the compared columns, a table finding that
sees changes in how columns relate to each other.

A size-type check (PSI, KS statistic, a rate change, the classifier's AUC) is
only graded above ``ok`` when its test is also significant at ``alpha``. Effect-size thresholds
alone fire on noise in small snapshots, and p-values alone fire on negligible
changes in large ones.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ds_radar.binning import (
    BinnedCounts,
    ColumnKind,
    bin_categorical_from_counts,
    bin_numeric,
    infer_kind,
    value_counts,
)
from ds_radar.metrics import DriftResult, chi_square_from_counts, ks_test, psi_from_counts
from ds_radar.multivariate import MIN_ROWS, DomainClassifierResult, domain_classifier_test
from ds_radar.quality import (
    CardinalityChange,
    ConstantChange,
    DuplicateChange,
    MissingChange,
    RangeChange,
    cardinality_change_from_counts,
    constant_change,
    constant_change_from_counts,
    constant_change_from_sorted,
    duplicate_change,
    missing_change,
    range_change,
    sorted_values,
    sorts_natively,
)
from ds_radar.schema import SchemaDiff, schema_diff
from ds_radar.skip import skip_reason


class Status(str, Enum):
    OK = "ok"
    WARN = "warn"
    DRIFT = "drift"

    @property
    def rank(self) -> int:
        return _RANK[self]


_RANK = {Status.OK: 0, Status.WARN: 1, Status.DRIFT: 2}


def worst(statuses: list[Status]) -> Status:
    return max(statuses, key=lambda s: s.rank, default=Status.OK)


@dataclass(frozen=True)
class Thresholds:
    """Warn and drift levels for each graded check.

    The PSI levels are the usual 0.1 / 0.25. The KS levels are the KS
    statistics that a shift of the mean of a normal column produces at those
    PSI levels (see docs/design.md), so both metrics grade a location shift
    alike. Rate thresholds are absolute changes: 0.02 is two percentage points.
    The out-of-range levels are shares of current values, like the new-category
    levels: a numeric value outside the reference range is what an unseen
    category is to a categorical column. The AUC levels apply to the held-out
    AUC of the multivariate check; at 5,000 rows per snapshot the classifier
    reaches them on about the location shifts that PSI grades at 0.1 / 0.25.
    The weighted levels apply only when :func:`compare` is given weights: warn
    when columns graded ``warn`` or worse hold ``weighted_warn`` of the total
    weight, drift when columns graded ``drift`` hold ``weighted_drift`` of it.
    ``range_trim`` leaves that many of the smallest and largest reference
    values out of the range check's bounds, for references with a few stray
    extremes; like ``n_bins`` it is a setting rather than a level.
    """

    psi_warn: float = 0.1
    psi_drift: float = 0.25
    ks_warn: float = 0.125
    ks_drift: float = 0.2
    missing_warn: float = 0.02
    missing_drift: float = 0.10
    new_share_warn: float = 0.01
    new_share_drift: float = 0.05
    out_of_range_warn: float = 0.01
    out_of_range_drift: float = 0.05
    duplicate_warn: float = 0.001
    duplicate_drift: float = 0.01
    auc_warn: float = 0.55
    auc_drift: float = 0.60
    weighted_warn: float = 0.1
    weighted_drift: float = 0.25
    alpha: float = 0.01
    n_bins: int = 10
    range_trim: int = 0

    def __post_init__(self) -> None:
        pairs = [
            ("psi", self.psi_warn, self.psi_drift),
            ("ks", self.ks_warn, self.ks_drift),
            ("missing", self.missing_warn, self.missing_drift),
            ("new_share", self.new_share_warn, self.new_share_drift),
            ("out_of_range", self.out_of_range_warn, self.out_of_range_drift),
            ("duplicate", self.duplicate_warn, self.duplicate_drift),
            ("weighted", self.weighted_warn, self.weighted_drift),
        ]
        for name, warn, drift in pairs:
            if not 0 <= warn <= drift:
                raise ValueError(f"need 0 <= {name}_warn <= {name}_drift, got {warn}, {drift}")
        if not 0.5 <= self.auc_warn <= self.auc_drift <= 1:
            raise ValueError(
                f"need 0.5 <= auc_warn <= auc_drift <= 1, got {self.auc_warn}, {self.auc_drift}"
            )
        if self.weighted_drift > 1:
            raise ValueError(f"need weighted_drift <= 1, got {self.weighted_drift}")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if (
            isinstance(self.range_trim, bool)
            or not isinstance(self.range_trim, int)
            or self.range_trim < 0
        ):
            raise ValueError(f"range_trim must be a non-negative integer, got {self.range_trim!r}")


@dataclass(frozen=True)
class Finding:
    """One graded check. ``value`` is the number the thresholds were applied to.

    ``column`` names the column a table-level finding is about (schema
    changes); findings in a :class:`ColumnReport` leave it unset.
    """

    check: str
    status: Status
    message: str
    value: float | None = None
    column: str | None = None


def _grade(value: float, warn: float, drift: float, p_value: float | None, alpha: float) -> Status:
    if p_value is not None and p_value >= alpha:
        return Status.OK
    if value >= drift:
        return Status.DRIFT
    if value >= warn:
        return Status.WARN
    return Status.OK


def _p(p_value: float | None) -> str:
    if p_value is None:
        return ""
    return ", p<0.001" if p_value < 0.001 else f", p={p_value:.3f}"


@dataclass(frozen=True)
class ColumnReport:
    """Everything computed for one column present in both snapshots.

    ``drift`` maps metric name to result and is empty when the column could not
    be compared (no non-missing values in a snapshot, or its kind changed) or
    was skipped; ``skipped`` then says why distribution checks were not run.
    ``bins`` holds the counts PSI and the chi-square test were computed from,
    under the same conditions as ``drift``. Numeric columns have
    ``value_range`` and categorical ones ``cardinality``. ``weight`` is the
    column's weight when the comparison was graded with weights, else ``None``.
    """

    column: str
    kind: ColumnKind
    findings: list[Finding]
    missing: MissingChange
    constant: ConstantChange
    drift: dict[str, DriftResult] = field(default_factory=dict)
    cardinality: CardinalityChange | None = None
    skipped: str | None = None
    bins: BinnedCounts | None = None
    value_range: RangeChange | None = None
    weight: float | None = None

    @property
    def status(self) -> Status:
        return worst([f.status for f in self.findings])


@dataclass(frozen=True)
class Comparison:
    """Result of :func:`compare`. ``multivariate`` holds the classifier test
    when it was requested and could run, else ``None``.

    ``weighted`` is true when the columns were graded by weight: the status
    is then the worst table finding (which includes ``weighted_drift``)
    instead of the worst of every finding.
    """

    schema: SchemaDiff
    duplicates: DuplicateChange
    columns: list[ColumnReport]
    table_findings: list[Finding]
    thresholds: Thresholds
    ignored: list[str] = field(default_factory=list)
    multivariate: DomainClassifierResult | None = None
    weighted: bool = False

    @property
    def status(self) -> Status:
        table = [f.status for f in self.table_findings]
        if self.weighted:
            return worst(table)
        return worst(table + [c.status for c in self.columns])

    def weighted_share(self, at_least: Status = Status.DRIFT) -> float:
        """Share of the total column weight on columns graded ``at_least`` or
        worse; ``nan`` without weights or when every weight is zero."""
        return _weighted_share(self.columns, at_least) if self.weighted else float("nan")

    def column(self, name: str) -> ColumnReport:
        for c in self.columns:
            if c.column == name:
                return c
        raise KeyError(name)

    def flagged(self, at_least: Status = Status.WARN) -> list[str]:
        """Names of the columns whose status is ``at_least`` or worse."""
        return [c.column for c in self.columns if c.status.rank >= at_least.rank]


def _weighted_share(columns: list[ColumnReport], at_least: Status) -> float:
    # fsum: the built-in sum of floats is compensated from Python 3.12 on,
    # so a share would otherwise differ in the last bit between versions
    total = math.fsum(c.weight or 0.0 for c in columns)
    if total == 0:
        return float("nan")
    return math.fsum(c.weight or 0.0 for c in columns if c.status.rank >= at_least.rank) / total


def _schema_findings(diff: SchemaDiff) -> list[Finding]:
    out = [
        Finding("removed_column", Status.DRIFT, f"column {c!r} was removed", column=c)
        for c in diff.removed
    ]
    out += [
        Finding("added_column", Status.WARN, f"column {c!r} was added", column=c)
        for c in diff.added
    ]
    for ch in diff.dtype_changes:
        status = Status.DRIFT if ch.kind_changed else Status.WARN
        msg = f"column {ch.column!r} changed type {ch.reference} -> {ch.current}"
        out.append(Finding("dtype_change", status, msg, column=ch.column))
    return out


def _share(x: float) -> str:
    """A share as a percentage that does not round a nonzero count to 0.0%."""
    text = f"{x:.1%}"
    return "<0.1%" if text == "0.0%" and x > 0 else text


def _range_message(r: RangeChange) -> str:
    if r.above == 0:
        where = f"{_share(r.share_below)} below"
    elif r.below == 0:
        where = f"{_share(r.share_above)} above"
    else:
        where = f"{_share(r.share_below)} below and {_share(r.share_above)} above"
    trimmed = f" without its {r.trim} most extreme values at each end" if r.trim else ""
    return f"{where} the reference range{trimmed}{_p(r.p_value)}"


def _duplicate_finding(d: DuplicateChange, t: Thresholds) -> Finding:
    status = _grade(d.delta, t.duplicate_warn, t.duplicate_drift, d.p_value, t.alpha)
    msg = f"duplicate rows {d.rate_reference:.2%} -> {d.rate_current:.2%}{_p(d.p_value)}"
    return Finding("duplicates", status, msg, d.delta)


# Columns named in the multivariate finding: those whose shuffling costs at
# least this much AUC, most important first.
_NAMED_IMPORTANCE = 0.005
_MAX_NAMED = 3


def _multivariate(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[ColumnReport],
    kinds: Mapping[str, ColumnKind],
    t: Thresholds,
    seed: int,
) -> tuple[Finding, DomainClassifierResult | None]:
    names = [c.column for c in columns if c.drift]
    if not names:
        return Finding("multivariate", Status.OK, "not run: no column was compared"), None
    if min(len(reference), len(current)) < MIN_ROWS:
        msg = f"not run: each snapshot needs at least {MIN_ROWS} rows"
        return Finding("multivariate", Status.OK, msg), None
    res = domain_classifier_test(
        reference,
        current,
        columns=names,
        kinds={c: k for c, k in kinds.items() if c in names},
        seed=seed,
    )
    status = _grade(res.auc, t.auc_warn, t.auc_drift, res.p_value, t.alpha)
    msg = f"classifier AUC {res.auc:.3f}{_p(res.p_value)}"
    ranked = sorted(res.importance.items(), key=lambda kv: -kv[1])
    named = [c for c, v in ranked if v >= _NAMED_IMPORTANCE][:_MAX_NAMED]
    if status is not Status.OK and named:
        msg += "; separated most by " + ", ".join(repr(c) for c in named)
    return Finding("multivariate", status, msg, res.auc), res


def _weighted_finding(columns: list[ColumnReport], t: Thresholds) -> Finding:
    drifted = _weighted_share(columns, Status.DRIFT)
    if np.isnan(drifted):
        return Finding("weighted_drift", Status.OK, "no compared column has a positive weight")
    flagged = _weighted_share(columns, Status.WARN)
    if drifted >= t.weighted_drift:
        status = Status.DRIFT
    elif flagged >= t.weighted_warn:
        status = Status.WARN
    else:
        status = Status.OK
    msg = f"{_share(drifted)} of the column weight drifted, {_share(flagged)} flagged"
    return Finding("weighted_drift", status, msg, drifted)


def _check_weights(weights: Mapping[str, float], default: float) -> None:
    if not (np.isfinite(default) and default >= 0):
        raise ValueError(f"default_weight must be finite and non-negative, got {default}")
    bad = sorted(c for c, w in weights.items() if not (np.isfinite(w) and w >= 0))
    if bad:
        raise ValueError(f"weights must be finite and non-negative, not for column(s) {bad}")


def _sorted_float(values: pd.Series) -> NDArray[np.float64]:
    return np.sort(values.dropna().to_numpy(dtype=np.float64))


def _as_float(sorted_native: NDArray[Any]) -> NDArray[np.float64]:
    # int64 -> float64 rounds monotonically, so the result stays sorted
    return sorted_native.astype(np.float64, copy=False)


def _compare_column(
    name: str,
    ref: pd.Series,
    cur: pd.Series,
    *,
    kind_changed: bool,
    forced_kind: ColumnKind | None,
    t: Thresholds,
) -> ColumnReport:
    kind = infer_kind(ref) if forced_kind is None else forced_kind
    miss = missing_change(ref, cur)
    # Hash a categorical column once: the constant, identifier, cardinality
    # and binning steps all start from the same value counts. Sort a numeric
    # column once: the constant check and the drift checks below share it.
    ref_counts = cur_counts = ref_sorted = cur_sorted = None
    if kind is ColumnKind.CATEGORICAL:
        ref_counts, cur_counts = value_counts(ref), value_counts(cur)
        const = constant_change_from_counts(ref_counts, cur_counts)
    elif sorts_natively(ref.dtype) and sorts_natively(cur.dtype):
        ref_sorted, cur_sorted = sorted_values(ref), sorted_values(cur)
        const = constant_change_from_sorted(ref_sorted, cur_sorted)
    else:
        const = constant_change(ref, cur)
    findings = [
        Finding(
            "missing",
            _grade(miss.delta, t.missing_warn, t.missing_drift, miss.p_value, t.alpha),
            f"missing {miss.rate_reference:.1%} -> {miss.rate_current:.1%}{_p(miss.p_value)}",
            miss.delta,
        )
    ]
    if const.became_constant:
        msg = f"column became constant ({const.top_value_current!r})"
        findings.append(Finding("constant", Status.DRIFT, msg))

    skipped = skip_reason(ref, kind, check_identifier=forced_kind is None, counts=ref_counts)
    if skipped is not None:
        return ColumnReport(name, kind, findings, miss, const, skipped=skipped)
    comparable = not kind_changed and const.n_unique_reference > 0 and const.n_unique_current > 0
    if not comparable:
        return ColumnReport(name, kind, findings, miss, const)

    ks = vr = card = None
    if ref_counts is None or cur_counts is None:
        # One sort per snapshot: the bins, the KS test and the range check
        # give the same results on sorted values, and SciPy's KS test is
        # several times faster when its input is already sorted.
        ref_x = _as_float(ref_sorted) if ref_sorted is not None else _sorted_float(ref)
        cur_x = _as_float(cur_sorted) if cur_sorted is not None else _sorted_float(cur)
        bins = bin_numeric(ref_x, cur_x, t.n_bins)
        ks = ks_test(ref_x, cur_x)
        vr = range_change(ref_x, cur_x, t.range_trim)
    else:
        bins = bin_categorical_from_counts(ref_counts, cur_counts)
        card = cardinality_change_from_counts(ref_counts, cur_counts)

    drift: dict[str, DriftResult] = {}
    drift["psi"] = DriftResult(
        "psi", psi_from_counts(bins.reference, bins.current), bins.n_reference, bins.n_current
    )
    drift["chi_square"] = chi_square_from_counts(bins.reference, bins.current)
    chi_p = drift["chi_square"].p_value
    value = drift["psi"].statistic
    status = _grade(value, t.psi_warn, t.psi_drift, chi_p, t.alpha)
    findings.append(Finding("psi", status, f"PSI {value:.3f}{_p(chi_p)}", value))

    if ks is not None and vr is not None:
        drift["ks"] = ks
        status = _grade(ks.statistic, t.ks_warn, t.ks_drift, ks.p_value, t.alpha)
        findings.append(
            Finding("ks", status, f"KS {ks.statistic:.3f}{_p(ks.p_value)}", ks.statistic)
        )
        status = _grade(vr.share, t.out_of_range_warn, t.out_of_range_drift, vr.p_value, t.alpha)
        findings.append(Finding("out_of_range", status, _range_message(vr), vr.share))
    if card is not None:
        status = _grade(card.new_share, t.new_share_warn, t.new_share_drift, card.p_value, t.alpha)
        noun = "category" if len(card.new) == 1 else "categories"
        msg = f"{len(card.new)} new {noun}, {card.new_share:.1%} of rows{_p(card.p_value)}"
        findings.append(Finding("new_categories", status, msg, card.new_share))
    return ColumnReport(name, kind, findings, miss, const, drift, card, bins=bins, value_range=vr)


ThresholdOverride = Thresholds | Mapping[str, Any]


def _resolve_thresholds(base: Thresholds, override: ThresholdOverride, column: str) -> Thresholds:
    if isinstance(override, Thresholds):
        return override
    known = {f.name for f in fields(Thresholds)}
    unknown = sorted(set(override) - known)
    if unknown:
        raise ValueError(f"unknown threshold(s) for column {column!r}: {unknown}")
    return replace(base, **override)


def _check_names(names: Iterable[str], available: set[str], what: str) -> None:
    unknown = sorted(set(names) - available)
    if unknown:
        raise ValueError(f"{what} name column(s) in neither snapshot: {unknown}")


def _check_header(header: Iterable[str], loaded: set[str], ignored: list[str]) -> set[str]:
    listed = {str(c) for c in header}
    extra = sorted(loaded - listed)
    if extra:
        raise ValueError(f"header does not list column(s) {extra} of the snapshots")
    unread = sorted(listed - loaded - set(ignored))
    if unread:
        raise ValueError(f"column(s) {unread} in the header were not read and are not ignored")
    return listed


def compare(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    thresholds: Thresholds | None = None,
    overrides: Mapping[str, ThresholdOverride] | None = None,
    kinds: Mapping[str, ColumnKind | str] | None = None,
    ignore: Iterable[str] = (),
    keys: Sequence[str] | None = None,
    multivariate: bool = False,
    seed: int = 0,
    weights: Mapping[str, float] | None = None,
    default_weight: float = 1.0,
    header: Iterable[str] | None = None,
) -> Comparison:
    """Compare a reference and a current snapshot of the same table.

    ``thresholds`` apply to every column and to the table-level checks.
    ``overrides`` maps a column to its own :class:`Thresholds`, or to a dict of
    the fields to change from ``thresholds`` (``{"psi_drift": 0.5}``).
    ``kinds`` forces a column to be compared as numeric or categorical, e.g. a
    small-integer code column as categorical. ``ignore`` drops columns from
    every check, including the schema diff and duplicate detection. ``keys``
    are the columns that identify a row for the duplicate check (default: all
    shared columns). Column names that match nothing raise ``ValueError``, so
    a typo in a config cannot silently disable a check.

    ``header`` lists the columns of both snapshot files when the frames were
    read without their ignored columns (as the command-line tool does). Names
    are then checked against ``header`` instead of the frames, and a column
    in ``header`` that is in neither frame must be in ``ignore``, so nothing
    is left out unnoticed.

    ``multivariate`` adds the classifier two-sample test on the columns whose
    distributions were compared (needs scikit-learn), graded on its held-out
    AUC with ``auc_warn`` / ``auc_drift``; ``seed`` makes it reproducible.

    ``weights`` switches from worst-of grading to grading by importance (for
    example a model's feature importances). Columns not named get
    ``default_weight``, so ``weights={}`` grades on the plain share of drifted
    columns and ``default_weight=0`` lets only the named columns count. The
    ``weighted_drift`` table finding is graded with ``weighted_warn`` /
    ``weighted_drift`` and replaces the column statuses in the overall one;
    schema, duplicate and multivariate findings still count on their own.
    """
    t = Thresholds() if thresholds is None else thresholds
    reference = reference.rename(columns=str)
    current = current.rename(columns=str)
    available = set(reference.columns) | set(current.columns)
    ignored = [str(c) for c in ignore]
    if header is not None:
        available = _check_header(header, available, ignored)
    overrides = {str(c): o for c, o in (overrides or {}).items()}
    forced = {str(c): ColumnKind(k) for c, k in (kinds or {}).items()}
    named_weights = None if weights is None else {str(c): w for c, w in weights.items()}
    _check_names(ignored, available, "ignore")
    _check_names(overrides, available, "overrides")
    _check_names(forced, available, "kinds")
    if named_weights is not None:
        _check_names(named_weights, available, "weights")
        if set(named_weights) & set(ignored):
            raise ValueError("an ignored column cannot have a weight")
        _check_weights(named_weights, default_weight)
    if keys is not None:
        _check_names([str(k) for k in keys], available, "keys")
        if set(map(str, keys)) & set(ignored):
            raise ValueError("a key column cannot also be ignored")

    reference = reference.drop(columns=ignored, errors="ignore")
    current = current.drop(columns=ignored, errors="ignore")
    diff = schema_diff(reference, current)
    kind_changed = {ch.column for ch in diff.dtype_changes if ch.kind_changed}
    columns = [
        _compare_column(
            c,
            reference[c],
            current[c],
            kind_changed=c in kind_changed,
            forced_kind=forced.get(c),
            t=_resolve_thresholds(t, overrides[c], c) if c in overrides else t,
        )
        for c in diff.common
    ]
    if named_weights is not None:
        columns = [
            replace(c, weight=float(named_weights.get(c.column, default_weight))) for c in columns
        ]
    # A column with a distinct value in every row (an identifier) makes every
    # row distinct; the column reports already counted the distinct values.
    n_ref, n_cur = len(reference), len(current)
    dups = duplicate_change(
        reference,
        current,
        subset=keys,
        unique_reference=[c.column for c in columns if c.constant.n_unique_reference == n_ref],
        unique_current=[c.column for c in columns if c.constant.n_unique_current == n_cur],
    )
    table = _schema_findings(diff) + [_duplicate_finding(dups, t)]
    mv = None
    if multivariate:
        finding, mv = _multivariate(reference, current, columns, forced, t, seed)
        table.append(finding)
    weighted = named_weights is not None
    if weighted:
        table.append(_weighted_finding(columns, t))
    return Comparison(diff, dups, columns, table, t, ignored, mv, weighted=weighted)
