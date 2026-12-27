"""Text, Markdown and HTML renderings of a :class:`~ds_radar.periods.PeriodComparison`.

All start with the worst status over the periods and the status of the
latest one, then show for each column when it was flagged: the text report as
one character per period, the Markdown report as a column table and a period
table, the HTML report as a column-by-period grid linked to each period's
findings.
"""

from __future__ import annotations

from ds_radar.compare import Comparison, Status
from ds_radar.periods import Period, PeriodComparison
from ds_radar.render import _CSS, _e, _md, _notes, _pill

# one character per period in the text grid; a space for a period not compared
_CELL = {Status.OK: ".", Status.WARN: "w", Status.DRIFT: "D"}


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def _rows_line(res: PeriodComparison) -> str:
    n_cur = sum(p.n_rows for p in res.periods)
    line = (
        f"rows: {res.n_reference} reference, {n_cur} current in "
        f"{_plural(len(res.periods), 'period')} of {res.freq!r} by {res.time_column!r}, "
        f"{len(res.compared)} compared"
    )
    if res.against == "previous":
        line += ", each with the previous compared period (the first with the reference)"
    elif res.against == "season":
        line += (
            f", each with the compared period a season of {_plural(res.season or 0, 'period')} "
            "earlier (the reference when there is none)"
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


def _baseline(p: Period) -> str:
    """What ``p`` was compared with: a period label, the reference, or nothing."""
    if p.comparison is None:
        return "-"
    return "reference" if p.baseline is None else p.baseline


def _n_flagged(res: PeriodComparison, column: str) -> int:
    return sum(s is not None and s is not Status.OK for s in res.column_statuses(column))


def _since(res: PeriodComparison, column: str) -> str:
    """Latest status of ``column`` and since when it holds, or how often it was flagged."""
    latest = res.latest.comparison
    assert latest is not None
    status = latest.column(column).status
    if status is Status.OK:
        n = _n_flagged(res, column)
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

    names = res.columns if verbose else res.flagged()
    table = [f.message for f in latest.comparison.table_findings if f.status is not Status.OK]
    if names or table:
        lines.append("")
    if names:
        width = max(len(n) for n in names)
        span = f"{res.periods[0].label} .. {res.periods[-1].label}"
        lines.append(f"{'':<{width}}  {span}")
        for name in names:
            cells = "".join(" " if s is None else _CELL[s] for s in res.column_statuses(name))
            lines.append(f"{name:<{width}}  {cells}  {_since(res, name)}")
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
        for name in names:
            status = latest.comparison.column(name).status
            onset = res.onset(name)
            since = "-" if onset is None else onset.label
            out.append(f"| `{_md(name)}` | {status.value} | {since} | {_n_flagged(res, name)} |")
    else:
        out.append("No column was flagged in any period.")

    previous = res.against != "reference"
    against = (" Against |", " --- |") if previous else ("", "")
    out += [
        "",
        "## Periods",
        "",
        f"| Period | Rows |{against[0]} Status | Flagged columns |",
        f"| --- | ---: |{against[1]} --- | --- |",
    ]
    for p in res.periods:
        baseline = ""
        if previous:
            baseline = f" {_md(_baseline(p))} |"
        if p.comparison is None:
            out.append(f"| {_md(p.label)} | {p.n_rows} |{baseline} not compared |  |")
            continue
        flagged = ", ".join(f"`{_md(c)}`" for c in p.comparison.flagged())
        table = "; ".join(
            _md(f.message) for f in p.comparison.table_findings if f.status is not Status.OK
        )
        cell = "; ".join(x for x in (flagged, table) if x)
        out.append(
            f"| {_md(p.label)} | {p.n_rows} |{baseline} {p.comparison.status.value} | {cell} |"
        )
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------- HTML

# Grid cells carry the same letters as the text report, so a status is never
# told by colour alone; ok cells stay neutral so the flagged ones stand out.
_GRID_CSS = """
.scroll.grid { margin: 8px 0; }
table.grid { width: auto; border-collapse: separate; border-spacing: 2px; }
table.grid th, table.grid td { border: 0; padding: 0; }
table.grid th.name, table.grid td.name {
  position: sticky; left: 0; background: var(--surface); padding: 0 8px 0 0;
  text-align: left; white-space: nowrap;
}
table.grid th.period {
  writing-mode: vertical-rl; transform: rotate(180deg); font-weight: 400;
  padding: 4px 0; white-space: nowrap;
}
table.grid td.cell a, table.grid td.cell span {
  display: block; width: 20px; height: 20px; line-height: 20px; border-radius: 3px;
  text-align: center; font-size: 11px; font-weight: 600; text-decoration: none;
}
td.cell.ok a { background: var(--surface-2); color: var(--text-2); }
td.cell.warn a { background: var(--warn); color: #191919; }
td.cell.drift a { background: var(--drift); color: #ffffff; }
td.cell.none span { border: 1px dashed var(--border); }
section.period { border-top: 1px solid var(--border); padding: 4px 0; }
section.period h3 { font-size: 14px; margin: 4px 0; }
section.period:target { background: var(--surface-2); }
"""


def _table_status(comparison: Comparison) -> Status:
    """Worst status of the table findings (schema, duplicates, multivariate)."""
    return max(
        (f.status for f in comparison.table_findings), default=Status.OK, key=lambda s: s.rank
    )


def _cell(status: Status | None, period: Period, anchor: str, what: str) -> str:
    if status is None:
        tip = f"{period.label}: not compared ({_plural(period.n_rows, 'row')})"
        return f'<td class="cell none"><span title="{_e(tip)}"></span></td>'
    tip = f"{what}, {period.label}: {status.value}"
    return (
        f'<td class="cell {status.value}"><a href="#{anchor}" title="{_e(tip)}">'
        f"{_CELL[status]}</a></td>"
    )


def _html_grid(res: PeriodComparison, names: list[str], anchors: list[str]) -> str:
    """Rows of flagged columns (and the table, when it was flagged) by period."""
    head = "".join(f'<th class="period">{_e(p.label)}</th>' for p in res.periods)
    rows = [f'<tr><th class="name">Column</th>{head}</tr>']
    table = [None if p.comparison is None else _table_status(p.comparison) for p in res.periods]
    if any(s is not None and s is not Status.OK for s in table):
        cells = "".join(
            _cell(s, p, a, "table") for s, p, a in zip(table, res.periods, anchors, strict=True)
        )
        rows.append(f'<tr><td class="name meta">(table)</td>{cells}</tr>')
    for name in names:
        statuses = res.column_statuses(name)
        cells = "".join(
            _cell(s, p, a, name) for s, p, a in zip(statuses, res.periods, anchors, strict=True)
        )
        rows.append(f'<tr><td class="name"><code>{_e(name)}</code></td>{cells}</tr>')
    return '<div class="scroll grid"><table class="grid">' + "".join(rows) + "</table></div>"


def _html_period(p: Period, anchor: str, previous: bool) -> str:
    rows = _plural(p.n_rows, "row")
    if p.comparison is None:
        return (
            f'<section class="period" id="{anchor}"><h3>{_e(p.label)} '
            f'<span class="meta">not compared, {rows}</span></h3></section>'
        )
    c = p.comparison
    items = [f"<li>{_pill(f.status)} {_e(f.message)}</li>" for f in c.table_findings]
    items = [i for i, f in zip(items, c.table_findings, strict=True) if f.status is not Status.OK]
    for name in c.flagged():
        report = c.column(name)
        items.append(
            f"<li>{_pill(report.status)} <code>{_e(name)}</code>: {_e(_notes(report))}</li>"
        )
    body = f'<ul class="findings">{"".join(items)}</ul>' if items else ""
    if previous:
        rows += f", against {_baseline(p)}"
    return (
        f'<section class="period" id="{anchor}"><h3>{_pill(c.status)} {_e(p.label)} '
        f'<span class="meta">{rows}</span></h3>{body}</section>'
    )


def periods_to_html(res: PeriodComparison, *, title: str = "ds-radar report") -> str:
    """A self-contained HTML page (no scripts, no external resources).

    A table of the flagged columns with their latest status and onset, then a
    grid with one row per flagged column (and one for the table findings when
    any was flagged) and one cell per period, marked like the text report.
    Each cell links to the period's section, which lists its flagged findings;
    the full comparison of every period is in the JSON report.
    """
    from ds_radar import __version__

    latest = res.latest
    assert latest.comparison is not None
    anchors = [f"period-{j}" for j in range(len(res.periods))]
    out = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{_e(title)}</title><style>{_CSS}{_GRID_CSS}</style></head><body><main>",
        f"<h1>{_e(title)}</h1>",
        f"<p>{_pill(res.status, big=True)} worst period; latest period "
        f"{_e(latest.label)} {_pill(latest.comparison.status)}</p>",
        f'<p class="meta">{_e(_sentence(_rows_line(res)))}. ds-radar {_e(__version__)}.</p>',
    ]
    skipped = _skipped_line(res)
    if skipped:
        out.append(f'<p class="meta">{_e(_sentence(skipped))}.</p>')

    names = res.flagged()
    out.append("<h2>Columns</h2>")
    if names:
        out.append(
            '<div class="scroll"><table><tr><th>Column</th><th>Latest</th>'
            '<th>Flagged since</th><th class="num">Periods flagged</th></tr>'
        )
        for name in names:
            onset = res.onset(name)
            out.append(
                f"<tr><td><code>{_e(name)}</code></td>"
                f"<td>{_pill(latest.comparison.column(name).status)}</td>"
                f"<td>{'-' if onset is None else _e(onset.label)}</td>"
                f'<td class="num">{_n_flagged(res, name)}</td></tr>'
            )
        out.append("</table></div>")
    else:
        out.append("<p>No column was flagged in any period.</p>")
    clean = [c for c in res.columns if c not in set(names)]
    if clean:
        listed = ", ".join(f"<code>{_e(c)}</code>" for c in clean)
        out.append(f'<p class="meta">Ok in every period: {listed}.</p>')

    out += [
        "<h2>By period</h2>",
        '<p class="legend">. ok, w warn, D drift; an empty cell is a period that was not '
        "compared. Each cell links to its period.</p>",
        _html_grid(res, names, anchors),
        "<h2>Periods</h2>",
    ]
    previous = res.against != "reference"
    out += [_html_period(p, a, previous) for p, a in zip(res.periods, anchors, strict=True)]
    out.append("</main></body></html>")
    return "\n".join(out) + "\n"
