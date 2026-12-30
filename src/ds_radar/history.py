"""Compare a report with the one from a previous run.

A pipeline that runs ds-radar on every batch sees the same known problems
again and again; what needs attention is what changed since the last run.
:func:`diff_reports` takes two JSON reports (as written by
:func:`ds_radar.report.to_dict`) and classifies every finding that is not
``ok`` in either of them:

- ``new``: not ``ok`` now, ``ok`` or absent before;
- ``worse``: ``warn`` before, ``drift`` now;
- ``unchanged``: the same non-``ok`` status in both;
- ``better``: ``drift`` before, ``warn`` now;
- ``resolved``: not ``ok`` before, ``ok`` or absent now.

Findings are matched by column and check. Working on the stored JSON rather
than on :class:`~ds_radar.compare.Comparison` objects means the previous run's
data is not needed, only its report.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from ds_radar.compare import Status, worst
from ds_radar.report import SCHEMA_VERSION

__all__ = ["Change", "FindingChange", "ReportDiff", "diff_reports", "read_report"]


class Change(str, Enum):
    NEW = "new"
    WORSE = "worse"
    UNCHANGED = "unchanged"
    BETTER = "better"
    RESOLVED = "resolved"


@dataclass(frozen=True)
class FindingChange:
    """One finding that is not ``ok`` in at least one of the two reports.

    ``column`` is ``None`` for table-wide findings (duplicate rows).
    ``before`` and ``after`` are ``None`` where the report has no such
    finding, e.g. for a column that did not exist yet. ``message`` comes from
    the current report, or from the previous one if the finding is gone.
    ``table`` marks a table finding (schema, duplicates, multivariate,
    weighted drift) as opposed to one of a column's own checks.
    """

    column: str | None
    check: str
    before: Status | None
    after: Status | None
    message: str
    table: bool = False

    @property
    def change(self) -> Change:
        before = (self.before or Status.OK).rank
        after = (self.after or Status.OK).rank
        if before == Status.OK.rank:
            return Change.NEW
        if after == Status.OK.rank:
            return Change.RESOLVED
        if after > before:
            return Change.WORSE
        if after < before:
            return Change.BETTER
        return Change.UNCHANGED


@dataclass(frozen=True)
class ReportDiff:
    """Status of both reports and every finding that changed or persisted.

    ``weighted`` is true when the current report was graded by column weight.
    """

    status_before: Status
    status_after: Status
    changes: list[FindingChange]
    weighted: bool = False

    def of(self, *kinds: Change) -> list[FindingChange]:
        """The changes of the given kinds, in report order."""
        return [c for c in self.changes if c.change in kinds]

    @property
    def regressions(self) -> list[FindingChange]:
        """New findings and findings that got worse."""
        return self.of(Change.NEW, Change.WORSE)

    def regression_status(self) -> Status:
        """Worst current status among the regressions; ``ok`` if there are none.

        A CI gate that fails on this instead of on the report's own status
        stops a pipeline once per problem rather than on every run until the
        problem is fixed. When the current report was graded by weight, only
        table findings count, as in its own status: a column regresses the
        gate through the ``weighted_drift`` finding.
        """
        return worst(
            [
                c.after
                for c in self.regressions
                if c.after is not None and (c.table or not self.weighted)
            ]
        )


_Key = tuple[str | None, str]


def _check_version(report: Mapping[str, Any], name: str) -> None:
    version = report.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"{name} report has schema_version {version!r}; this version of ds-radar "
            f"reads {SCHEMA_VERSION}"
        )


def _table_column(finding: Mapping[str, Any]) -> str | None:
    column = finding.get("column")
    if column is None and finding["check"] != "duplicates":
        # Reports written by 0.1.0 do not name the column of a schema finding;
        # the message is the only stable identity they have.
        return f"({finding['message']})"
    return column


def _findings(report: Mapping[str, Any]) -> dict[_Key, tuple[Status, str, bool]]:
    out: dict[_Key, tuple[Status, str, bool]] = {}

    def add(key: _Key, finding: Mapping[str, Any], table: bool) -> None:
        status = Status(finding["status"])
        if key not in out or status.rank > out[key][0].rank:
            out[key] = (status, finding["message"], table)

    for f in report["table_findings"]:
        add((_table_column(f), f["check"]), f, True)
    for col in report["columns"]:
        for f in col["findings"]:
            add((col["column"], f["check"]), f, False)
    return out


def diff_reports(previous: Mapping[str, Any], current: Mapping[str, Any]) -> ReportDiff:
    """Classify the findings of ``current`` against those of ``previous``.

    Both arguments are reports in the form of :func:`ds_radar.report.to_dict`
    (or the parsed JSON file). Findings that are ``ok`` (or absent) in both
    are left out. Current findings come first, in report order, followed by
    the resolved ones in the previous report's order.

    Raises :class:`ValueError` if either report has a different
    ``schema_version``.
    """
    _check_version(previous, "previous")
    _check_version(current, "current")
    before = _findings(previous)
    after = _findings(current)

    changes: list[FindingChange] = []
    for key, (status, message, table) in after.items():
        old = before.get(key)
        old_status = None if old is None else old[0]
        if status is Status.OK and (old_status is None or old_status is Status.OK):
            continue
        changes.append(FindingChange(key[0], key[1], old_status, status, message, table))
    for key, (status, message, table) in before.items():
        if key in after or status is Status.OK:
            continue
        changes.append(FindingChange(key[0], key[1], status, None, message, table))
    weighted = current.get("grading") == "weighted"
    return ReportDiff(Status(previous["status"]), Status(current["status"]), changes, weighted)


def read_report(path: str | Path, *, periods: bool = False) -> dict[str, Any]:
    """Load a JSON report written by ``ds-radar --format json``.

    A report by period (``--by-period``) is accepted only with
    ``periods=True``; it cannot be diffed with :func:`diff_reports`.

    Raises :class:`ValueError` if the file is not a ds-radar report of a
    schema version this release reads.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from None
    by_period = isinstance(data, dict) and data.get("mode") == "periods"
    if by_period and not periods:
        raise ValueError(f"{path} is a report by period, not of a single comparison")
    required = ("periods", "columns") if by_period else ("table_findings", "columns")
    if not isinstance(data, dict) or any(key not in data for key in required):
        raise ValueError(f"{path} is not a ds-radar JSON report")
    _check_version(data, str(path))
    return data
