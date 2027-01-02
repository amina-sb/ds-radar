"""Human-readable renderings of a :class:`~ds_radar.compare.Comparison`.

Every renderer lists columns worst status first, keeping the input order within
a status, so the columns that need attention are at the top of a long table.
Given a :class:`~ds_radar.history.ReportDiff` against the previous run's
report, each also opens with what changed since that run.
"""

from __future__ import annotations

import html
import math
from itertools import pairwise

import numpy as np

from ds_radar.binning import BinnedCounts, ColumnKind
from ds_radar.compare import ColumnReport, Comparison, Finding, Status
from ds_radar.history import Change, FindingChange, ReportDiff
from ds_radar.multivariate import DomainClassifierResult


def _ordered(comparison: Comparison) -> list[ColumnReport]:
    return sorted(comparison.columns, key=lambda c: -c.status.rank)


def _counts(comparison: Comparison) -> str:
    flagged = comparison.flagged()
    n = len(comparison.columns)
    parts = [f"{len(flagged)} of {n} column{'' if n == 1 else 's'} flagged"]
    by_status = [
        f"{count} {s.value}"
        for s in (Status.DRIFT, Status.WARN)
        if (count := sum(c.status is s for c in comparison.columns))
    ]
    if flagged:
        parts[0] += f" ({', '.join(by_status)})"
    skipped = sum(c.skipped is not None for c in comparison.columns)
    if skipped:
        parts.append(f"{skipped} skipped")
    return ", ".join(parts)


def _notes(c: ColumnReport) -> str:
    if c.skipped is not None:
        return f"skipped: {c.skipped}"
    return "; ".join(f.message for f in c.findings if f.status is not Status.OK)


def _flagged_findings(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if f.status is not Status.OK]


def _gating_table_findings(comparison: Comparison) -> list[Finding]:
    """Flagged table findings, and the weighted verdict even when it is ok:
    with weights it decides the status, so the report always says why."""
    return [
        f
        for f in comparison.table_findings
        if f.status is not Status.OK or f.check == "weighted_drift"
    ]


def _weight(comparison: Comparison, c: ColumnReport) -> str:
    """A column's share of the total weight, the number the grading uses."""
    total = math.fsum(x.weight or 0.0 for x in comparison.columns)
    if c.weight is None or total == 0:
        return "-"
    if c.weight == 0:
        return "0"
    text = f"{c.weight / total:.1%}"
    return "<0.1%" if text == "0.0%" else text


# ------------------------------------------------------- since the previous run

# Listing order of the changes; unchanged findings are only counted, since
# the rest of the report lists them anyway.
_LISTED = (Change.NEW, Change.WORSE, Change.BETTER, Change.RESOLVED)


def _listed_changes(diff: ReportDiff) -> list[FindingChange]:
    return [c for kind in _LISTED for c in diff.of(kind)]


def _diff_counts(diff: ReportDiff) -> str:
    counts = [
        f"{n} {kind.value}"
        for kind in (Change.NEW, Change.WORSE, Change.UNCHANGED, Change.BETTER, Change.RESOLVED)
        if (n := len(diff.of(kind)))
    ]
    return ", ".join(counts) or "nothing flagged in either report"


def _where(c: FindingChange) -> str:
    return "(table)" if c.column is None else c.column


def _was(status: Status | None) -> str:
    return "-" if status is None else status.value


# ---------------------------------------------------------------- plain text


# The Markdown report lists the importances of this many columns; the HTML
# report and the JSON have all of them.
MAX_LISTED_IMPORTANCE = 5


def _importance(mv: DomainClassifierResult) -> list[tuple[str, float]]:
    return sorted(mv.importance.items(), key=lambda kv: -kv[1])


def to_text(
    comparison: Comparison, *, verbose: bool = False, diff: ReportDiff | None = None
) -> str:
    """A short terminal summary: the overall status and one line per problem.

    With ``verbose`` every column is listed, including those graded ``ok``.
    With ``diff`` (the current report against the previous run's), a line
    counting the changes and one line per new, worse, better or resolved
    finding come before the problems; ``-`` marks a finding that was absent.
    """
    d = comparison.duplicates
    lines = [
        f"status: {comparison.status.value.upper()}",
        f"rows: {d.n_reference} reference, {d.n_current} current; {_counts(comparison)}",
    ]
    if diff is not None:
        lines.append(
            f"since the previous report ({diff.status_before.value.upper()}): {_diff_counts(diff)}"
        )
        changes = [
            (
                c.change.value,
                _where(c),
                c.check,
                f"{_was(c.before)} -> {_was(c.after)}",
                c.message,
            )
            for c in _listed_changes(diff)
        ]
        if changes:
            widths = [max(len(row[i]) for row in changes) for i in range(4)]
            lines.append("")
            lines += [
                "  ".join(cell.ljust(w) for cell, w in zip(row[:4], widths, strict=True))
                + f"  {row[4]}"
                for row in changes
            ]
    rows: list[tuple[str, str, str]] = [
        ("(table)", f.status.value, f.message) for f in _gating_table_findings(comparison)
    ]
    for c in _ordered(comparison):
        if verbose or c.status is not Status.OK:
            rows.append((c.column, c.status.value, _notes(c)))
    if rows:
        width = max(len(r[0]) for r in rows)
        lines.append("")
        lines += [f"{name:<{width}}  {status:<5}  {notes}".rstrip() for name, status, notes in rows]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ Markdown


def _md(text: object) -> str:
    """Escape a value for a Markdown table cell."""
    return str(text).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


# checks that have their own column in the Markdown table
_TABULATED = {"psi", "ks", "missing"}


def _table_notes(c: ColumnReport) -> str:
    if c.skipped is not None:
        return f"skipped: {c.skipped}"
    return "; ".join(
        f.message for f in c.findings if f.status is not Status.OK and f.check not in _TABULATED
    )


def _stat(c: ColumnReport, metric: str) -> str:
    r = c.drift.get(metric)
    return "" if r is None else f"{r.statistic:.3f}"


def _markdown_diff(diff: ReportDiff) -> list[str]:
    out = [
        "## Since the previous report",
        "",
        f"Previous status: {diff.status_before.value.upper()}; {_diff_counts(diff)}.",
    ]
    changes = _listed_changes(diff)
    if changes:
        out += [
            "",
            "| Change | Column | Check | Before | Now | Message |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        out += [
            f"| {c.change.value} | `{_md(_where(c))}` | {c.check} | {_was(c.before)} "
            f"| {_was(c.after)} | {_md(c.message)} |"
            for c in changes
        ]
    return [*out, ""]


def to_markdown(
    comparison: Comparison, *, title: str = "ds-radar report", diff: ReportDiff | None = None
) -> str:
    """A Markdown report: status, table-level findings, a column table and the
    flagged findings of each column.

    With ``diff``, a "Since the previous report" section with a table of the
    new, worse, better and resolved findings comes right after the status.
    """
    d = comparison.duplicates
    out = [
        f"# {title}",
        "",
        f"**Status: {comparison.status.value.upper()}** - {_counts(comparison)}.",
        "",
        f"Rows: {d.n_reference} reference, {d.n_current} current.",
        "",
    ]
    if diff is not None:
        out += _markdown_diff(diff)
    out += ["## Table", ""]
    out += [f"- **{f.status.value}** {_md(f.message)}" for f in comparison.table_findings]
    if comparison.multivariate is not None:
        ranked = _importance(comparison.multivariate)[:MAX_LISTED_IMPORTANCE]
        drops = ", ".join(f"`{_md(c)}` {v:.3f}" for c, v in ranked)
        out.append(f"- multivariate: AUC drop when a column is shuffled: {drops}")
    if comparison.ignored:
        out.append(f"- ignored: {', '.join(f'`{c}`' for c in comparison.ignored)}")

    weighted = comparison.weighted
    out += [
        "",
        "## Columns",
        "",
        "| Column | Kind | Status |"
        + (" Weight |" if weighted else "")
        + " PSI | KS | Missing | Notes |",
        "| --- | --- | --- |" + (" ---: |" if weighted else "") + " ---: | ---: | --- | --- |",
    ]
    for c in _ordered(comparison):
        m = c.missing
        missing = f"{m.rate_reference:.1%} -> {m.rate_current:.1%}"
        cells = [
            f"`{_md(c.column)}`",
            "-" if c.skipped is not None else c.kind.value,
            c.status.value,
            *([_weight(comparison, c)] if weighted else []),
            _stat(c, "psi"),
            _stat(c, "ks"),
            missing,
            _md(_table_notes(c)),
        ]
        out.append("| " + " | ".join(cells) + " |")

    flagged = [c for c in _ordered(comparison) if c.status is not Status.OK]
    if flagged:
        out += ["", "## Flagged columns"]
        for c in flagged:
            out += ["", f"### `{c.column}` - {c.status.value}", ""]
            out += [f"- **{f.status.value}** {f.message}" for f in _flagged_findings(c.findings)]
            if c.cardinality is not None and c.cardinality.vanished:
                shown = ", ".join(repr(v) for v in c.cardinality.vanished[:10])
                more = c.cardinality.n_vanished - min(10, len(c.cardinality.vanished))
                out.append(
                    f"- vanished categories: {shown}{f' and {more} more' if more > 0 else ''}"
                )
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------- HTML

# Status colours come with the status word in the same element, never alone.
# Reference and current are the first two categorical hues, stepped for each
# colour scheme.
_CSS = """
:root {
  color-scheme: light;
  --surface: #ffffff; --surface-2: #f5f5f4; --border: #e2e2e0;
  --text: #191919; --text-2: #666666;
  --reference: #257de0; --current: #f47230;
  --ok: #0aac23; --warn: #fbb315; --drift: #dc3c3d;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --surface: #191919; --surface-2: #232323; --border: #3a3a3a;
    --text: #efefef; --text-2: #9c9c9c;
    --reference: #338ced; --current: #e76624;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 24px 16px 48px; background: var(--surface); color: var(--text);
  font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif;
}
main { max-width: 960px; margin: 0 auto; }
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 16px; margin: 32px 0 8px; }
.meta { color: var(--text-2); }
p.meta { margin: 4px 0; }
code { font: 13px ui-monospace, SFMono-Regular, Menlo, monospace; }
.pill {
  display: inline-block; padding: 0 8px; border-radius: 9px; font-size: 12px;
  font-weight: 600; line-height: 18px; color: #191919; white-space: nowrap;
}
.pill.ok { background: var(--ok); }
.pill.warn { background: var(--warn); }
.pill.drift { background: var(--drift); color: #ffffff; }
.pill.big { font-size: 14px; line-height: 24px; padding: 0 12px; border-radius: 12px; }
ul.findings { list-style: none; padding: 0; margin: 8px 0; }
ul.findings li { margin: 4px 0; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
th { color: var(--text-2); font-weight: 600; font-size: 12px; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
details.column { border: 1px solid var(--border); border-radius: 8px; margin: 8px 0; }
details.column > summary { padding: 8px 12px; cursor: pointer; }
details.column > div { padding: 0 12px 12px; }
details.bins summary { color: var(--text-2); cursor: pointer; font-size: 12px; }
details.bins table { max-width: 480px; font-size: 12px; }
.legend { color: var(--text-2); font-size: 12px; margin: 8px 0 4px; }
.swatch {
  display: inline-block; width: 10px; height: 10px; border-radius: 2px;
  margin: 0 4px 0 12px; vertical-align: -1px;
}
.legend .swatch:first-child { margin-left: 0; }
svg.dist { display: block; width: 100%; max-width: 560px; height: auto; }
svg.dist text { fill: var(--text-2); font-size: 11px; }
svg.dist .reference { fill: var(--reference); }
svg.dist .current { fill: var(--current); }
svg.dist .axis { stroke: var(--border); }
svg.dist g.bin:hover .band { fill: var(--surface-2); }
"""

# At most this many bins are drawn for a categorical column: the categories
# with the largest share in either snapshot, in their usual order.
MAX_CHART_BINS = 15
_LABEL_CHARS = 22


def _e(text: object) -> str:
    return html.escape(str(text), quote=True)


def _pill(status: Status, *, big: bool = False) -> str:
    cls = f"pill {status.value}{' big' if big else ''}"
    return f'<span class="{cls}">{status.value}</span>'


def _short(text: str) -> str:
    return text if len(text) <= _LABEL_CHARS else text[: _LABEL_CHARS - 1] + "…"


def _edge(x: float) -> str:
    """A bin edge for a chart label: at most four significant digits, and
    thousands separators instead of an exponent for large values."""
    if abs(x) >= 1_000:
        digits = len(f"{abs(x):.0f}")
        return f"{round(x, 4 - digits):,.0f}"
    return f"{x:.4g}"


def _exact(x: float) -> str:
    return np.format_float_positional(x, trim="-")


def _bin_labels(bins: BinnedCounts) -> list[tuple[str, str]]:
    """(short label, full description) of every bin. Numeric bins are right-closed."""
    if bins.kind is ColumnKind.CATEGORICAL:
        return [(_short(str(v)), repr(v)) for v in bins.labels]
    edges = [float(e) for e in bins.labels[:-1]]
    if not edges:
        return [("all values", "all values")]
    out = [(f"≤ {_edge(edges[0])}", f"(-inf, {_exact(edges[0])}]")]
    out += [
        (f"{_edge(lo)} – {_edge(hi)}", f"({_exact(lo)}, {_exact(hi)}]")
        for lo, hi in pairwise(edges)
    ]
    out.append((f"> {_edge(edges[-1])}", f"({_exact(edges[-1])}, inf)"))
    return out


def _shown_bins(bins: BinnedCounts) -> list[int]:
    n = len(bins.labels)
    if bins.kind is ColumnKind.NUMERIC or n <= MAX_CHART_BINS:
        return list(range(n))
    share = np.maximum(bins.reference / bins.n_reference, bins.current / bins.n_current)
    top = np.argsort(-share, kind="stable")[:MAX_CHART_BINS]
    return sorted(int(i) for i in top)


def _bar(x: float, y: float, width: float, height: float, cls: str) -> str:
    """A horizontal bar from the baseline ``x`` with a rounded data end."""
    if width <= 0:
        return ""
    r = min(height / 2, 3.0, width)
    return (
        f'<path class="{cls}" d="M{x:.1f},{y:.1f}h{width - r:.1f}'
        f"a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{r:.1f}v{height - 2 * r:.1f}"
        f'a{r:.1f},{r:.1f} 0 0 1 {-r:.1f},{r:.1f}h{-(width - r):.1f}z"/>'
    )


def _chart(column: str, bins: BinnedCounts) -> str:
    """Paired horizontal bars of the reference and current share of each bin,
    followed by the exact counts in a collapsed table."""
    labels = _bin_labels(bins)
    shown = _shown_bins(bins)
    ref = bins.reference / bins.n_reference
    cur = bins.current / bins.n_current
    top = float(max(ref[shown].max(), cur[shown].max())) or 1.0

    label_w, plot_w, row_h, bar_h, gap = 150, 380, 24, 8, 2
    height = len(shown) * row_h + 20
    parts = [
        f'<svg class="dist" viewBox="0 0 {label_w + plot_w + 10} {height}" role="img" '
        f'aria-label="Share of rows per bin of {_e(column)}, reference and current">'
    ]
    for row, i in enumerate(shown):
        y = row * row_h
        short, full = labels[i]
        tip = (
            f"{full}: reference {ref[i]:.1%} ({bins.reference[i]}), "
            f"current {cur[i]:.1%} ({bins.current[i]})"
        )
        y0 = y + (row_h - 2 * bar_h - gap) / 2
        parts += [
            f'<g class="bin"><title>{_e(tip)}</title>',
            f'<rect class="band" x="0" y="{y}" width="{label_w + plot_w}" height="{row_h}" '
            'fill="transparent"/>',
            f'<text x="{label_w - 8}" y="{y + row_h / 2 + 4:.1f}" text-anchor="end">'
            f"{_e(short)}</text>",
            _bar(label_w, y0, plot_w * ref[i] / top, bar_h, "reference"),
            _bar(label_w, y0 + bar_h + gap, plot_w * cur[i] / top, bar_h, "current"),
            "</g>",
        ]
    axis_y = len(shown) * row_h
    parts += [
        f'<line class="axis" x1="{label_w}" y1="0" x2="{label_w}" y2="{axis_y}"/>',
        f'<text x="{label_w}" y="{axis_y + 14}">0%</text>',
        f'<text x="{label_w + plot_w}" y="{axis_y + 14}" text-anchor="end">{top:.0%}</text>',
        "</svg>",
    ]
    hidden = len(labels) - len(shown)
    note = ""
    if hidden:
        rest = [i for i in range(len(labels)) if i not in set(shown)]
        note = (
            f'<p class="meta">{hidden} more categories not drawn: {ref[rest].sum():.1%} of '
            f"reference rows, {cur[rest].sum():.1%} of current rows.</p>"
        )
    rows = "".join(
        f'<tr><td>{_e(full)}</td><td class="num">{bins.reference[i]}</td>'
        f'<td class="num">{ref[i]:.1%}</td><td class="num">{bins.current[i]}</td>'
        f'<td class="num">{cur[i]:.1%}</td></tr>'
        for i, (_, full) in enumerate(labels)
    )
    table = (
        '<details class="bins"><summary>Counts per bin</summary><div class="scroll"><table>'
        '<tr><th>Bin</th><th class="num">Reference</th><th class="num">%</th>'
        f'<th class="num">Current</th><th class="num">%</th></tr>{rows}</table></div></details>'
    )
    legend = (
        '<p class="legend"><span class="swatch" style="background:var(--reference)"></span>'
        'reference<span class="swatch" style="background:var(--current)"></span>current</p>'
    )
    return legend + "".join(parts) + note + table


def _values_line(what: str, values: list[object], total: int, limit: int = 20) -> str:
    shown = ", ".join(f"<code>{_e(repr(v))}</code>" for v in values[:limit])
    more = total - min(limit, len(values))
    return f"<p>{what}: {shown}{f' and {more} more' if more > 0 else ''}</p>"


def _column_section(c: ColumnReport, anchor: str) -> str:
    is_open = " open" if c.status is not Status.OK else ""
    kind = "skipped" if c.skipped is not None else c.kind.value
    out = [
        f'<details class="column" id="{anchor}"{is_open}><summary>{_pill(c.status)} '
        f'<code>{_e(c.column)}</code> <span class="meta">{kind}</span></summary><div>'
    ]
    if c.skipped is not None:
        out.append(f'<p class="meta">Distribution not compared: {_e(c.skipped)}.</p>')
    out.append('<ul class="findings">')
    out += [f"<li>{_pill(f.status)} {_e(f.message)}</li>" for f in c.findings]
    out.append("</ul>")
    if c.cardinality is not None:
        if c.cardinality.new:
            out.append(_values_line("new categories", c.cardinality.new, c.cardinality.n_new))
        if c.cardinality.vanished:
            out.append(
                _values_line(
                    "vanished categories", c.cardinality.vanished, c.cardinality.n_vanished
                )
            )
    if c.value_range is not None:
        r = c.value_range
        bounds = ""
        if r.trim:
            bounds = (
                f" (bounds {_edge(r.lower)} to {_edge(r.upper)} without the {r.trim} "
                "most extreme at each end)"
            )
        out.append(
            f"<p>range: reference {_edge(r.reference_min)} to {_edge(r.reference_max)}{bounds}, "
            f"current {_edge(r.current_min)} to {_edge(r.current_max)}</p>"
        )
    if c.bins is not None:
        out.append(_chart(c.column, c.bins))
    out.append("</div></details>")
    return "".join(out)


def _html_importance(comparison: Comparison, anchors: dict[str, str]) -> str:
    mv = comparison.multivariate
    if mv is None:
        return ""
    finding = next(f for f in comparison.table_findings if f.check == "multivariate")
    is_open = " open" if finding.status is not Status.OK else ""
    rows = "".join(
        f'<tr><td><a href="#{anchors[c]}"><code>{_e(c)}</code></a></td>'
        f'<td class="num">{v:.3f}</td></tr>'
        for c, v in _importance(mv)
    )
    return (
        f'<details class="bins"{is_open}><summary>Multivariate check: drop in held-out AUC '
        f"when a column is shuffled ({mv.n_test} held-out rows)</summary>"
        f'<table><tr><th>Column</th><th class="num">AUC drop</th></tr>{rows}</table></details>'
    )


def _html_status(status: Status | None) -> str:
    return '<span class="meta">absent</span>' if status is None else _pill(status)


def _html_diff(diff: ReportDiff, anchors: dict[str, str]) -> list[str]:
    out = [
        "<h2>Since the previous report</h2>",
        f"<p>Previous status {_pill(diff.status_before)}; {_e(_diff_counts(diff))}.</p>",
    ]
    changes = _listed_changes(diff)
    if not changes:
        return out
    out.append(
        '<div class="scroll"><table><tr><th>Change</th><th>Column</th><th>Check</th>'
        "<th>Before</th><th>Now</th><th>Message</th></tr>"
    )
    for c in changes:
        name = f"<code>{_e(_where(c))}</code>"
        if c.column in anchors:
            name = f'<a href="#{anchors[c.column]}">{name}</a>'
        out.append(
            f"<tr><td>{c.change.value}</td><td>{name}</td><td>{_e(c.check)}</td>"
            f"<td>{_html_status(c.before)}</td><td>{_html_status(c.after)}</td>"
            f"<td>{_e(c.message)}</td></tr>"
        )
    out.append("</table></div>")
    return out


def to_html(
    comparison: Comparison, *, title: str = "ds-radar report", diff: ReportDiff | None = None
) -> str:
    """A self-contained HTML page: no scripts and no external resources, so it can
    be stored as a CI artifact or attached to an email and opened anywhere.

    It has the content of :func:`to_markdown` plus, for each compared column,
    a chart of the reference and current share of rows per bin (the bins PSI
    and the chi-square test used) with the exact counts in a table. With
    ``diff``, the changes since the previous report follow the status, with
    links to the sections of columns that are still in the report.
    """
    from ds_radar import __version__

    d = comparison.duplicates
    ordered = _ordered(comparison)
    anchors = {id(c): f"col-{i}" for i, c in enumerate(ordered)}
    out = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{_e(title)}</title><style>{_CSS}</style></head><body><main>",
        f"<h1>{_e(title)}</h1>",
        f"<p>{_pill(comparison.status, big=True)} {_e(_counts(comparison))}</p>",
        f'<p class="meta">Rows: {d.n_reference} reference, {d.n_current} current. '
        f"ds-radar {_e(__version__)}.</p>",
    ]
    if diff is not None:
        out += _html_diff(diff, {c.column: anchors[id(c)] for c in ordered})
    out += ["<h2>Table</h2>", '<ul class="findings">']
    out += [f"<li>{_pill(f.status)} {_e(f.message)}</li>" for f in comparison.table_findings]
    if comparison.ignored:
        names = ", ".join(f"<code>{_e(c)}</code>" for c in comparison.ignored)
        out.append(f'<li><span class="meta">ignored:</span> {names}</li>')
    out.append("</ul>")
    if comparison.multivariate is not None:
        by_name = {c.column: anchors[id(c)] for c in ordered}
        out.append(_html_importance(comparison, by_name))
    weighted = comparison.weighted
    weight_th = '<th class="num">Weight</th>' if weighted else ""
    out += [
        "<h2>Columns</h2>",
        '<div class="scroll"><table><tr><th>Column</th><th>Kind</th><th>Status</th>'
        f'{weight_th}<th class="num">PSI</th><th class="num">KS</th><th>Missing</th>'
        "<th>Notes</th></tr>",
    ]
    for c in ordered:
        m = c.missing
        weight_td = f'<td class="num">{_weight(comparison, c)}</td>' if weighted else ""
        out.append(
            f'<tr><td><a href="#{anchors[id(c)]}"><code>{_e(c.column)}</code></a></td>'
            f"<td>{'-' if c.skipped is not None else c.kind.value}</td><td>{_pill(c.status)}</td>"
            f'{weight_td}<td class="num">{_stat(c, "psi")}</td>'
            f'<td class="num">{_stat(c, "ks")}</td>'
            f"<td>{m.rate_reference:.1%} → {m.rate_current:.1%}</td>"
            f"<td>{_e(_table_notes(c))}</td></tr>"
        )
    out += ["</table></div>", "<h2>Details</h2>"]
    out += [_column_section(c, anchors[id(c)]) for c in ordered]
    t = comparison.thresholds
    rows = "".join(
        f'<tr><td><code>{name}</code></td><td class="num">{value}</td></tr>'
        for name, value in vars(t).items()
    )
    out += [
        '<h2>Thresholds</h2><details class="bins"><summary>Values used for grading</summary>',
        f"<table>{rows}</table></details>",
        "</main></body></html>",
    ]
    return "\n".join(out) + "\n"
