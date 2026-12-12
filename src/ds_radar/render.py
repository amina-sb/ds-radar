"""Human-readable renderings of a :class:`~ds_radar.compare.Comparison`.

Both renderers list columns worst status first, keeping the input order within
a status, so the columns that need attention are at the top of a long table.
"""

from __future__ import annotations

from ds_radar.compare import ColumnReport, Comparison, Finding, Status


def _ordered(comparison: Comparison) -> list[ColumnReport]:
    return sorted(comparison.columns, key=lambda c: -c.status.rank)


def _counts(comparison: Comparison) -> str:
    flagged = comparison.flagged()
    n = len(comparison.columns)
    parts = [f"{len(flagged)} of {n} column{'' if n == 1 else 's'} flagged"]
    by_status = [
        f"{sum(c.status is s for c in comparison.columns)} {s.value}"
        for s in (Status.DRIFT, Status.WARN)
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


# ---------------------------------------------------------------- plain text


def to_text(comparison: Comparison, *, verbose: bool = False) -> str:
    """A short terminal summary: the overall status and one line per problem.

    With ``verbose`` every column is listed, including those graded ``ok``.
    """
    d = comparison.duplicates
    lines = [
        f"status: {comparison.status.value.upper()}",
        f"rows: {d.n_reference} reference, {d.n_current} current; {_counts(comparison)}",
    ]
    rows: list[tuple[str, str, str]] = [
        ("(table)", f.status.value, f.message) for f in _flagged_findings(comparison.table_findings)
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


def to_markdown(comparison: Comparison, *, title: str = "ds-radar report") -> str:
    """A Markdown report: status, table-level findings, a column table and the
    flagged findings of each column."""
    d = comparison.duplicates
    out = [
        f"# {title}",
        "",
        f"**Status: {comparison.status.value.upper()}** - {_counts(comparison)}.",
        "",
        f"Rows: {d.n_reference} reference, {d.n_current} current.",
        "",
        "## Table",
        "",
    ]
    out += [f"- **{f.status.value}** {_md(f.message)}" for f in comparison.table_findings]
    if comparison.ignored:
        out.append(f"- ignored: {', '.join(f'`{c}`' for c in comparison.ignored)}")

    out += [
        "",
        "## Columns",
        "",
        "| Column | Kind | Status | PSI | KS | Missing | Notes |",
        "| --- | --- | --- | ---: | ---: | --- | --- |",
    ]
    for c in _ordered(comparison):
        m = c.missing
        missing = f"{m.rate_reference:.1%} -> {m.rate_current:.1%}"
        cells = [
            f"`{_md(c.column)}`",
            "-" if c.skipped is not None else c.kind.value,
            c.status.value,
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
                more = len(c.cardinality.vanished) - 10
                out.append(
                    f"- vanished categories: {shown}{f' and {more} more' if more > 0 else ''}"
                )
    return "\n".join(out) + "\n"
