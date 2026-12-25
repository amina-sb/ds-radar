"""Text and Markdown renderings of a :class:`~ds_radar.periods.PeriodComparison`.

Both start with the worst status over the periods and the status of the
latest one, then show for each column when it was flagged: the text report as
one character per period, the Markdown report as a column table and a period
table.
"""

from __future__ import annotations

import pandas as pd

from ds_radar.compare import Status
from ds_radar.periods import Period, PeriodComparison
from ds_radar.render import _md

# one character per period in the text grid; a space for a period not compared
_CELL = {Status.OK: ".", Status.WARN: "w", Status.DRIFT: "D"}


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def _rows_line(res: PeriodComparison) -> str:
    assert res.latest.comparison is not None
    n_ref = res.latest.comparison.duplicates.n_reference
    n_cur = sum(p.n_rows for p in res.periods)
    line = (
        f"rows: {n_ref} reference, {n_cur} current in {_plural(len(res.periods), 'period')} "
        f"of {res.freq!r} by {res.time_column!r}, {len(res.compared)} compared"
    )
    if res.missing_time:
        line += f"; {res.missing_time} without a timestamp, left out"
    return line


def _skipped(res: PeriodComparison) -> list[Period]:
    return [p for p in res.periods if p.comparison is None]


def _skipped_line(res: PeriodComparison, limit: int = 10) -> str | None:
    skipped = _skipped(res)
    if not skipped:
        return None
    shown = ", ".join(f"{p.label} ({p.n_rows})" for p in skipped[:limit])
    more = f" and {len(skipped) - limit} more" if len(skipped) > limit else ""
    return f"not compared, fewer than {res.min_rows} rows: {shown}{more}"


def _row(statuses: pd.DataFrame, column: str) -> list[str | None]:
    return list(statuses.loc[column])


def _n_flagged(statuses: pd.DataFrame, column: str) -> int:
    return sum(s in (Status.WARN.value, Status.DRIFT.value) for s in _row(statuses, column))


def _since(res: PeriodComparison, statuses: pd.DataFrame, column: str) -> str:
    """Latest status of ``column`` and since when it holds, or how often it was flagged."""
    latest = res.latest.comparison
    assert latest is not None
    status = latest.column(column).status
    if status is Status.OK:
        n = _n_flagged(statuses, column)
        if n == 0:
            return "ok in every period"
        return f"ok in the latest period, flagged in {_plural(n, 'period')}"
    onset = res.onset(column)
    assert onset is not None
    return f"{status.value} in the latest period, flagged since {onset.label}"


def periods_to_text(res: PeriodComparison, *, verbose: bool = False) -> str:
    """A terminal summary with one row per flagged column and one character per period.

    ``.`` is ok, ``w`` warn, ``D`` drift and a space a period that was not
    compared. With ``verbose`` every column is listed.
    """
    latest = res.latest
    assert latest.comparison is not None
    lines = [
        f"status: {res.status.value.upper()} (worst period); "
        f"latest period {latest.label}: {latest.comparison.status.value.upper()}",
        _rows_line(res),
    ]
    skipped = _skipped_line(res)
    if skipped:
        lines.append(skipped)

    statuses = res.statuses()
    names = list(statuses.index) if verbose else res.flagged()
    table = [f.message for f in latest.comparison.table_findings if f.status is not Status.OK]
    if names or table:
        lines.append("")
    if names:
        width = max(len(n) for n in names)
        span = f"{res.periods[0].label} .. {res.periods[-1].label}"
        lines.append(f"{'':<{width}}  {span}")
        for name in names:
            cells = "".join(" " if s is None else _CELL[Status(s)] for s in _row(statuses, name))
            lines.append(f"{name:<{width}}  {cells}  {_since(res, statuses, name)}")
    if table:
        lines += [f"(table, latest period)  {m}" for m in table]
    return "\n".join(lines) + "\n"


def periods_to_markdown(res: PeriodComparison, *, title: str = "ds-radar report") -> str:
    """A Markdown report: status, a table of the flagged columns with their onset,
    and a table of the periods with the columns flagged in each."""
    latest = res.latest
    assert latest.comparison is not None
    out = [
        f"# {title}",
        "",
        f"**Status: {res.status.value.upper()}** (worst period); latest period "
        f"{_md(latest.label)}: **{latest.comparison.status.value.upper()}**.",
        "",
        _md(_sentence(_rows_line(res))) + ".",
        "",
    ]
    skipped = _skipped_line(res)
    if skipped:
        out += [_md(_sentence(skipped)) + ".", ""]

    names = res.flagged()
    out += ["## Columns", ""]
    if names:
        out += [
            "| Column | Latest | Flagged since | Periods flagged |",
            "| --- | --- | --- | ---: |",
        ]
        statuses = res.statuses()
        for name in names:
            status = latest.comparison.column(name).status
            onset = res.onset(name)
            since = "-" if onset is None else onset.label
            out.append(
                f"| `{_md(name)}` | {status.value} | {since} | {_n_flagged(statuses, name)} |"
            )
    else:
        out.append("No column was flagged in any period.")

    out += [
        "",
        "## Periods",
        "",
        "| Period | Rows | Status | Flagged columns |",
        "| --- | ---: | --- | --- |",
    ]
    for p in res.periods:
        if p.comparison is None:
            out.append(f"| {_md(p.label)} | {p.n_rows} | not compared |  |")
            continue
        flagged = ", ".join(f"`{_md(c)}`" for c in p.comparison.flagged())
        table = "; ".join(
            _md(f.message) for f in p.comparison.table_findings if f.status is not Status.OK
        )
        cell = "; ".join(x for x in (flagged, table) if x)
        out.append(f"| {_md(p.label)} | {p.n_rows} | {p.comparison.status.value} | {cell} |")
    return "\n".join(out) + "\n"
