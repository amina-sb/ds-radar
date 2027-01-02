"""Plain-data form of a :class:`~ds_radar.compare.Comparison`, and of a
:class:`~ds_radar.periods.PeriodComparison` (``"mode": "periods"``).

:func:`to_dict` turns a comparison into nested dicts and lists of JSON types
only, so it can be written with :func:`json.dumps`, stored next to a pipeline
run and diffed between runs. The layout is versioned by ``schema_version``;
fields are only added within a version, never renamed or removed.

Numbers that are undefined (``nan``, e.g. the top-value share of an all-missing
column) become ``null``, as JSON has no NaN. Category values keep their JSON
type when they have one and are otherwise written with ``str``.

With ``bins=True`` each compared column also carries the counts its PSI and
chi-square test were computed from, so a stored report can be re-drawn or
checked without the snapshots; :func:`bins_from_dict` reads them back, and
:func:`comparison_from_dict` reads a whole report back into a
:class:`~ds_radar.compare.Comparison` that the renderers accept, and
:func:`periods_from_dict` does the same for a report by period.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from ds_radar.binning import BinnedCounts, ColumnKind
from ds_radar.compare import ColumnReport, Comparison, Finding, Status, Thresholds
from ds_radar.metrics import DriftResult
from ds_radar.multivariate import DomainClassifierResult
from ds_radar.periods import Period, PeriodComparison
from ds_radar.quality import (
    CardinalityChange,
    ConstantChange,
    DuplicateChange,
    MissingChange,
    RangeChange,
)
from ds_radar.schema import DtypeChange, SchemaDiff

SCHEMA_VERSION = 1

# Lists of new / vanished categories are cut to this many values; the counts
# are always complete. A free-text column can produce one new category per row.
MAX_LISTED_VALUES = 50


def _scalar(value: object) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is pd.NaT or value is pd.NA:  # NaT is a datetime subclass
        return None
    if isinstance(value, (pd.Timestamp, dt.date, dt.datetime)):
        return value.isoformat()
    return str(value)


def _values(values: list[object], limit: int) -> list[Any]:
    return [_scalar(v) for v in values[:limit]]


def _finding(f: Finding) -> dict[str, Any]:
    return {
        "check": f.check,
        "status": f.status.value,
        "message": f.message,
        "value": _scalar(f.value),
    }


def _table_finding(f: Finding) -> dict[str, Any]:
    return {**_finding(f), "column": f.column}


def _missing(m: MissingChange) -> dict[str, Any]:
    return {
        "rate_reference": m.rate_reference,
        "rate_current": m.rate_current,
        "delta": m.delta,
        "missing_reference": m.missing_reference,
        "missing_current": m.missing_current,
        "p_value": m.p_value,
    }


def _cardinality(c: CardinalityChange, limit: int) -> dict[str, Any]:
    return {
        "n_unique_reference": c.n_unique_reference,
        "n_unique_current": c.n_unique_current,
        "n_new": c.n_new,
        "n_vanished": c.n_vanished,
        "new": _values(c.new, limit),
        "vanished": _values(c.vanished, limit),
        "new_share": c.new_share,
        "p_value": c.p_value,
    }


def _range(r: RangeChange) -> dict[str, Any]:
    return {
        "reference_min": _scalar(r.reference_min),
        "reference_max": _scalar(r.reference_max),
        "current_min": _scalar(r.current_min),
        "current_max": _scalar(r.current_max),
        "trim": r.trim,
        "lower": _scalar(r.lower),
        "upper": _scalar(r.upper),
        "below": r.below,
        "above": r.above,
        "share": r.share,
        "p_value": r.p_value,
    }


def _duplicates(d: DuplicateChange) -> dict[str, Any]:
    return {
        "columns": list(d.columns),
        "n_reference": d.n_reference,
        "n_current": d.n_current,
        "duplicates_reference": d.duplicates_reference,
        "duplicates_current": d.duplicates_current,
        "rate_reference": d.rate_reference,
        "rate_current": d.rate_current,
        "p_value": d.p_value,
    }


def _multivariate(m: DomainClassifierResult) -> dict[str, Any]:
    ranked = sorted(m.importance.items(), key=lambda kv: -kv[1])
    return {
        "auc": m.auc,
        "p_value": m.p_value,
        "n_train": m.n_train,
        "n_test": m.n_test,
        "columns": list(m.columns),
        "importance": [{"column": c, "auc_drop": v} for c, v in ranked],
    }


def _edge(x: float) -> float | str:
    # an edge is an observed reference value, so it is infinite only if the
    # reference holds infinities; JSON has no literal for them
    if math.isfinite(x):
        return x
    return "inf" if x > 0 else "-inf"


def _bins(b: BinnedCounts) -> dict[str, Any]:
    out: dict[str, Any]
    if b.kind is ColumnKind.NUMERIC:
        out = {"edges": [_edge(float(e)) for e in b.labels[:-1]]}
    else:
        out = {"labels": [_scalar(v) for v in b.labels]}
    out["reference"] = b.reference.tolist()
    out["current"] = b.current.tolist()
    return out


def bins_from_dict(column: Mapping[str, Any]) -> BinnedCounts | None:
    """The bin counts of one column entry of a report written with ``bins=True``.

    ``column`` is an element of the report's ``columns`` list. Returns
    ``None`` when the entry has no counts: the report was written without
    them, or the column's distribution was not compared. Numeric bins get
    their ``inf`` last label back; categorical labels are the JSON values
    (a timestamp category comes back as its ISO string).
    """
    entry = column.get("bins")
    if entry is None:
        return None
    kind = ColumnKind(column["kind"])
    if kind is ColumnKind.NUMERIC:
        labels: list[Any] = [float(e) for e in entry["edges"]] + [float("inf")]
    else:
        labels = list(entry["labels"])
    ref = np.asarray(entry["reference"], dtype=np.int64)
    cur = np.asarray(entry["current"], dtype=np.int64)
    if not len(labels) == ref.size == cur.size:
        raise ValueError(
            f"column {column.get('column')!r}: {len(labels)} bins but "
            f"{ref.size} reference and {cur.size} current counts"
        )
    return BinnedCounts(kind, labels, ref, cur)


def _column(c: ColumnReport, limit: int, bins: bool) -> dict[str, Any]:
    const = c.constant
    return {
        "column": c.column,
        "kind": c.kind.value,
        "status": c.status.value,
        "skipped": c.skipped,
        "n_reference": c.missing.n_reference,
        "n_current": c.missing.n_current,
        "findings": [_finding(f) for f in c.findings],
        "missing": _missing(c.missing),
        "constant": {
            "n_unique_reference": const.n_unique_reference,
            "n_unique_current": const.n_unique_current,
            "top_value_reference": _scalar(const.top_value_reference),
            "top_value_current": _scalar(const.top_value_current),
            "top_share_reference": _scalar(const.top_share_reference),
            "top_share_current": _scalar(const.top_share_current),
        },
        "drift": {
            name: {k: _scalar(v) for k, v in asdict(r).items()} for name, r in c.drift.items()
        },
        "cardinality": None if c.cardinality is None else _cardinality(c.cardinality, limit),
        "range": None if c.value_range is None else _range(c.value_range),
        "bins": _bins(c.bins) if bins and c.bins is not None else None,
        "weight": c.weight,
    }


def to_dict(
    comparison: Comparison, *, max_values: int = MAX_LISTED_VALUES, bins: bool = False
) -> dict[str, Any]:
    """Everything in ``comparison`` as JSON-compatible dicts and lists.

    ``max_values`` caps the new / vanished category lists of each column;
    ``n_new`` and ``n_vanished`` give the full counts. ``bins`` adds each
    compared column's bin edges or categories and counts under ``bins``
    (``null`` otherwise). The counts are not capped: a categorical column
    adds one entry per category seen in either snapshot.
    """
    from ds_radar import __version__

    if max_values < 0:
        raise ValueError("max_values must be non-negative")
    counts = {s.value: 0 for s in Status}
    for c in comparison.columns:
        counts[c.status.value] += 1
    schema = comparison.schema
    mv = comparison.multivariate
    return {
        "schema_version": SCHEMA_VERSION,
        "ds_radar_version": __version__,
        "status": comparison.status.value,
        "grading": "weighted" if comparison.weighted else "worst",
        "summary": {
            "columns_compared": len(comparison.columns),
            "columns_skipped": sum(c.skipped is not None for c in comparison.columns),
            "columns_by_status": counts,
            "flagged": comparison.flagged(),
        },
        "schema": {
            "added": list(schema.added),
            "removed": list(schema.removed),
            "dtype_changes": [asdict(ch) for ch in schema.dtype_changes],
        },
        "duplicates": _duplicates(comparison.duplicates),
        "table_findings": [_table_finding(f) for f in comparison.table_findings],
        "multivariate": None if mv is None else _multivariate(mv),
        "columns": [_column(c, max_values, bins) for c in comparison.columns],
        "ignored": list(comparison.ignored),
        "thresholds": asdict(comparison.thresholds),
    }


def to_json(comparison: Comparison, *, indent: int | None = 2, **kwargs: Any) -> str:
    """:func:`to_dict` serialised with :func:`json.dumps`; ``kwargs`` go to :func:`to_dict`."""
    return json.dumps(to_dict(comparison, **kwargs), indent=indent, allow_nan=False)


def _number(value: Any) -> float:
    return math.nan if value is None else float(value)


def _finding_from_dict(f: Mapping[str, Any]) -> Finding:
    return Finding(f["check"], Status(f["status"]), f["message"], f["value"], f.get("column"))


def _drift_from_dict(d: Mapping[str, Any]) -> DriftResult:
    return DriftResult(**{**d, "statistic": _number(d["statistic"])})


def _column_from_dict(c: Mapping[str, Any]) -> ColumnReport:
    n_ref, n_cur = c["n_reference"], c["n_current"]
    m = c["missing"]
    missing = MissingChange(
        n_ref, n_cur, m["missing_reference"], m["missing_current"], m["p_value"]
    )
    k = c["constant"]
    constant = ConstantChange(
        k["n_unique_reference"],
        k["n_unique_current"],
        k["top_value_reference"],
        k["top_value_current"],
        _number(k["top_share_reference"]),
        _number(k["top_share_current"]),
    )
    card = c["cardinality"]
    cardinality = None
    if card is not None:
        cardinality = CardinalityChange(
            card["n_unique_reference"],
            card["n_unique_current"],
            list(card["new"]),
            list(card["vanished"]),
            card["new_share"],
            card["p_value"],
            new_total=card["n_new"],
            vanished_total=card["n_vanished"],
        )
    r = c["range"]
    value_range = None
    if r is not None:
        # the range check counts the non-missing values of each snapshot
        value_range = RangeChange(
            n_reference=n_ref - m["missing_reference"],
            n_current=n_cur - m["missing_current"],
            reference_min=_number(r["reference_min"]),
            reference_max=_number(r["reference_max"]),
            current_min=_number(r["current_min"]),
            current_max=_number(r["current_max"]),
            below=r["below"],
            above=r["above"],
            p_value=r["p_value"],
            # reports written before 0.10.0 have no trim and no bounds
            trim=r.get("trim", 0),
            lower=_number(r.get("lower")),
            upper=_number(r.get("upper")),
        )
    return ColumnReport(
        column=c["column"],
        kind=ColumnKind(c["kind"]),
        findings=[_finding_from_dict(f) for f in c["findings"]],
        missing=missing,
        constant=constant,
        drift={name: _drift_from_dict(d) for name, d in c["drift"].items()},
        cardinality=cardinality,
        skipped=c["skipped"],
        bins=bins_from_dict(c),
        value_range=value_range,
        weight=c.get("weight"),
    )


def _check_version(report: Mapping[str, Any]) -> None:
    version = report.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"report has schema_version {version!r}; this version of ds-radar reads "
            f"{SCHEMA_VERSION}"
        )


def comparison_from_dict(report: Mapping[str, Any]) -> Comparison:
    """Read a report in the form of :func:`to_dict` (or its parsed JSON) back.

    The result renders like the comparison the report was written from: the
    same text, Markdown and status, and the same HTML when the report holds
    the bin counts (``bins=True``; without them the HTML has no charts).
    What JSON cannot hold stays as written: category values without a JSON
    type come back as strings, and an infinite range bound as ``nan``. Only
    the first ``max_values`` new and vanished categories are listed, with
    the full counts in :attr:`~ds_radar.quality.CardinalityChange.n_new` and
    ``n_vanished``. ``schema.common`` holds the compared columns.

    Raises :class:`ValueError` for a report by period or of another
    ``schema_version``.
    """
    if report.get("mode") == "periods":
        raise ValueError(
            "this is a report by period, not of a single comparison; read it with periods_from_dict"
        )
    _check_version(report)
    columns = [_column_from_dict(c) for c in report["columns"]]
    s = report["schema"]
    schema = SchemaDiff(
        added=list(s["added"]),
        removed=list(s["removed"]),
        dtype_changes=[DtypeChange(**d) for d in s["dtype_changes"]],
        common=[c.column for c in columns],
    )
    d = report["duplicates"]
    duplicates = DuplicateChange(
        list(d["columns"]),
        d["n_reference"],
        d["n_current"],
        d["duplicates_reference"],
        d["duplicates_current"],
        d["p_value"],
    )
    mv = report["multivariate"]
    multivariate = None
    if mv is not None:
        multivariate = DomainClassifierResult(
            auc=mv["auc"],
            p_value=mv["p_value"],
            columns=list(mv["columns"]),
            importance={i["column"]: i["auc_drop"] for i in mv["importance"]},
            n_train=mv["n_train"],
            n_test=mv["n_test"],
        )
    return Comparison(
        schema=schema,
        duplicates=duplicates,
        columns=columns,
        table_findings=[_finding_from_dict(f) for f in report["table_findings"]],
        thresholds=Thresholds(**report["thresholds"]),
        ignored=list(report["ignored"]),
        multivariate=multivariate,
        weighted=report.get("grading") == "weighted",
    )


def periods_to_dict(
    result: PeriodComparison, *, max_values: int = MAX_LISTED_VALUES, bins: bool = False
) -> dict[str, Any]:
    """A :class:`~ds_radar.periods.PeriodComparison` as JSON-compatible data.

    ``periods`` lists every period with its full comparison in the layout of
    :func:`to_dict` (``null`` for a period that was not compared) and the
    label of the period it was compared with in ``baseline`` (``null`` for
    the reference); ``columns`` summarises each column over the periods, with
    the label of its onset. ``max_values`` and ``bins`` apply to each
    period's comparison as in :func:`to_dict`.
    """
    from ds_radar import __version__

    latest = result.latest.comparison
    assert latest is not None
    columns = []
    for name in result.columns:
        onset = result.onset(name)
        row = result.column_statuses(name)
        columns.append(
            {
                "column": name,
                "latest": latest.column(name).status.value,
                "onset": None if onset is None else onset.label,
                "periods_flagged": sum(s is not None and s is not Status.OK for s in row),
                "statuses": [None if s is None else s.value for s in row],
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "ds_radar_version": __version__,
        "mode": "periods",
        "status": result.status.value,
        "time_column": result.time_column,
        "freq": result.freq,
        "min_rows": result.min_rows,
        "against": result.against,
        "season": result.season,
        "n_reference": result.n_reference,
        "missing_time": result.missing_time,
        "latest": result.latest.label,
        "columns": columns,
        "periods": [
            {
                "label": p.label,
                "start": p.start.isoformat(),
                "end": p.end.isoformat(),
                "n_rows": p.n_rows,
                "status": None if p.status is None else p.status.value,
                "baseline": p.baseline,
                "comparison": (
                    None
                    if p.comparison is None
                    else to_dict(p.comparison, max_values=max_values, bins=bins)
                ),
            }
            for p in result.periods
        ],
    }


def periods_to_json(result: PeriodComparison, *, indent: int | None = 2, **kwargs: Any) -> str:
    """:func:`periods_to_dict` serialised with :func:`json.dumps`."""
    return json.dumps(periods_to_dict(result, **kwargs), indent=indent, allow_nan=False)


def _period_from_dict(p: Mapping[str, Any], freq: str) -> Period:
    try:
        period = pd.Period(p["start"], freq=freq)
    except (ValueError, TypeError) as e:
        raise ValueError(f"period {p['label']!r} has an invalid frequency {freq!r}: {e}") from None
    # the label names the period in the grid, the links and --previous-style
    # diffs; a report edited by hand or written with another pandas alias
    # could disagree with it
    if str(period) != p["label"]:
        raise ValueError(
            f"period {p['label']!r} starts at {p['start']}, which is period {str(period)!r} "
            f"of {freq!r}"
        )
    comparison = p["comparison"]
    return Period(
        label=p["label"],
        period=period,
        n_rows=p["n_rows"],
        comparison=None if comparison is None else comparison_from_dict(comparison),
        baseline=p["baseline"],
    )


def periods_from_dict(report: Mapping[str, Any]) -> PeriodComparison:
    """Read a report in the form of :func:`periods_to_dict` back.

    Each period's comparison is read with :func:`comparison_from_dict` and
    has the same limits; the periods themselves (label, bounds, row count,
    baseline) come back exactly. The per-column summary under ``columns``
    is derived from the periods and is not read.

    Raises :class:`ValueError` for a report of a single comparison, of
    another ``schema_version``, or with a period whose label is not the
    period of ``freq`` starting at its ``start``.
    """
    if report.get("mode") != "periods":
        raise ValueError(
            "this is a report of a single comparison, not by period; read it with "
            "comparison_from_dict"
        )
    _check_version(report)
    freq = report["freq"]
    periods = [_period_from_dict(p, freq) for p in report["periods"]]
    if not any(p.comparison is not None for p in periods):
        raise ValueError("the report has no compared period")
    return PeriodComparison(
        time_column=report["time_column"],
        freq=freq,
        min_rows=report["min_rows"],
        periods=periods,
        missing_time=report["missing_time"],
        against=report["against"],
        season=report["season"],
    )
