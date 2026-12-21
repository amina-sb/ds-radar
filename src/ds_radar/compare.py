"""Compare two snapshots of a table and grade every finding.

:func:`compare` runs the schema diff, the table-level duplicate check and, for
each column the snapshots share, the drift metrics and quality checks of
:mod:`ds_radar.metrics` and :mod:`ds_radar.quality`. Each check becomes a
:class:`Finding` graded ``ok``, ``warn`` or ``drift``; a column's status is its
worst finding and the comparison's status is the worst overall.

A size-type check (PSI, KS statistic, a rate change) is only graded above
``ok`` when its test is also significant at ``alpha``. Effect-size thresholds
alone fire on noise in small snapshots, and p-values alone fire on negligible
changes in large ones.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from ds_radar.binning import BinnedCounts, ColumnKind, bin_columns, infer_kind
from ds_radar.metrics import DriftResult, chi_square_from_counts, ks_test, psi_from_counts
from ds_radar.quality import (
    CardinalityChange,
    ConstantChange,
    DuplicateChange,
    MissingChange,
    RangeChange,
    cardinality_change,
    constant_change,
    duplicate_change,
    missing_change,
    range_change,
)
from ds_radar.schema import SchemaDiff, schema_diff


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
    category is to a categorical column.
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
    alpha: float = 0.01
    n_bins: int = 10

    def __post_init__(self) -> None:
        pairs = [
            ("psi", self.psi_warn, self.psi_drift),
            ("ks", self.ks_warn, self.ks_drift),
            ("missing", self.missing_warn, self.missing_drift),
            ("new_share", self.new_share_warn, self.new_share_drift),
            ("out_of_range", self.out_of_range_warn, self.out_of_range_drift),
            ("duplicate", self.duplicate_warn, self.duplicate_drift),
        ]
        for name, warn, drift in pairs:
            if not 0 <= warn <= drift:
                raise ValueError(f"need 0 <= {name}_warn <= {name}_drift, got {warn}, {drift}")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")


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
    ``value_range`` and categorical ones ``cardinality``.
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

    @property
    def status(self) -> Status:
        return worst([f.status for f in self.findings])


@dataclass(frozen=True)
class Comparison:
    schema: SchemaDiff
    duplicates: DuplicateChange
    columns: list[ColumnReport]
    table_findings: list[Finding]
    thresholds: Thresholds
    ignored: list[str] = field(default_factory=list)

    @property
    def status(self) -> Status:
        return worst([f.status for f in self.table_findings] + [c.status for c in self.columns])

    def column(self, name: str) -> ColumnReport:
        for c in self.columns:
            if c.column == name:
                return c
        raise KeyError(name)

    def flagged(self, at_least: Status = Status.WARN) -> list[str]:
        """Names of the columns whose status is ``at_least`` or worse."""
        return [c.column for c in self.columns if c.status.rank >= at_least.rank]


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
    return f"{where} the reference range{_p(r.p_value)}"


def _duplicate_finding(d: DuplicateChange, t: Thresholds) -> Finding:
    status = _grade(d.delta, t.duplicate_warn, t.duplicate_drift, d.p_value, t.alpha)
    msg = f"duplicate rows {d.rate_reference:.2%} -> {d.rate_current:.2%}{_p(d.p_value)}"
    return Finding("duplicates", status, msg, d.delta)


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


def _skip_reason(ref: pd.Series, kind: ColumnKind, *, check_identifier: bool) -> str | None:
    """Why the distribution of this column should not be compared, if it should not.

    Timestamps move forward between snapshots by construction, and identifiers
    are new in every batch, so both would always be graded as drift. A column
    whose kind was set explicitly is never treated as an identifier.
    """
    dtype = ref.dtype
    if (
        pd.api.types.is_datetime64_any_dtype(dtype)
        or pd.api.types.is_timedelta64_dtype(dtype)
        or isinstance(dtype, pd.PeriodDtype)
    ):
        return "datetime column"
    if check_identifier and kind is ColumnKind.CATEGORICAL:
        values = ref.dropna()
        n_unique = values.nunique()
        if n_unique >= ID_MIN_UNIQUE and n_unique >= ID_UNIQUE_RATIO * len(values):
            return f"identifier-like: {n_unique / len(values):.0%} of reference values are distinct"
    if check_identifier and kind is ColumnKind.NUMERIC:
        return _numeric_identifier_reason(ref.dropna())
    return None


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

    skipped = _skip_reason(ref, kind, check_identifier=forced_kind is None)
    if skipped is not None:
        return ColumnReport(name, kind, findings, miss, const, skipped=skipped)
    comparable = not kind_changed and const.n_unique_reference > 0 and const.n_unique_current > 0
    if not comparable:
        return ColumnReport(name, kind, findings, miss, const)

    bins = bin_columns(ref, cur, kind=kind, n_bins=t.n_bins)
    drift: dict[str, DriftResult] = {}
    drift["psi"] = DriftResult(
        "psi", psi_from_counts(bins.reference, bins.current), bins.n_reference, bins.n_current
    )
    drift["chi_square"] = chi_square_from_counts(bins.reference, bins.current)
    chi_p = drift["chi_square"].p_value
    value = drift["psi"].statistic
    status = _grade(value, t.psi_warn, t.psi_drift, chi_p, t.alpha)
    findings.append(Finding("psi", status, f"PSI {value:.3f}{_p(chi_p)}", value))

    card = vr = None
    if kind is ColumnKind.NUMERIC:
        ks = drift["ks"] = ks_test(ref, cur)
        status = _grade(ks.statistic, t.ks_warn, t.ks_drift, ks.p_value, t.alpha)
        findings.append(
            Finding("ks", status, f"KS {ks.statistic:.3f}{_p(ks.p_value)}", ks.statistic)
        )
        vr = range_change(ref, cur)
        status = _grade(vr.share, t.out_of_range_warn, t.out_of_range_drift, vr.p_value, t.alpha)
        findings.append(Finding("out_of_range", status, _range_message(vr), vr.share))
    else:
        card = cardinality_change(ref, cur)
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


def compare(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    thresholds: Thresholds | None = None,
    overrides: Mapping[str, ThresholdOverride] | None = None,
    kinds: Mapping[str, ColumnKind | str] | None = None,
    ignore: Iterable[str] = (),
    keys: Sequence[str] | None = None,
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
    """
    t = Thresholds() if thresholds is None else thresholds
    reference = reference.rename(columns=str)
    current = current.rename(columns=str)
    available = set(reference.columns) | set(current.columns)
    ignored = [str(c) for c in ignore]
    overrides = {str(c): o for c, o in (overrides or {}).items()}
    forced = {str(c): ColumnKind(k) for c, k in (kinds or {}).items()}
    _check_names(ignored, available, "ignore")
    _check_names(overrides, available, "overrides")
    _check_names(forced, available, "kinds")
    if keys is not None:
        _check_names([str(k) for k in keys], available, "keys")
        if set(map(str, keys)) & set(ignored):
            raise ValueError("a key column cannot also be ignored")

    reference = reference.drop(columns=ignored, errors="ignore")
    current = current.drop(columns=ignored, errors="ignore")
    diff = schema_diff(reference, current)
    kind_changed = {ch.column for ch in diff.dtype_changes if ch.kind_changed}
    dups = duplicate_change(reference, current, subset=keys)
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
    table = _schema_findings(diff) + [_duplicate_finding(dups, t)]
    return Comparison(diff, dups, columns, table, t, ignored)
