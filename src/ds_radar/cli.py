"""``ds-radar`` command: compare two snapshot files and gate on the result.

The report goes to stdout or ``--output``. The exit status lets the command
stop a pipeline:

* ``0`` - the overall status is below ``--fail-on``
* ``1`` - the overall status is at or above ``--fail-on``
* ``2`` - bad arguments or unreadable input

With ``--previous``, the report starts with what changed since the previous
run's JSON report, and ``--fail-on-new`` applies ``--fail-on`` to the new and
worsened findings only, so a known problem stops the pipeline once.

With ``--by-period COL``, the current snapshot is compared with the reference
one calendar period of ``COL`` at a time and ``--fail-on`` applies to the worst
period.

With ``--from-report FILE`` instead of the snapshots, a stored JSON report (of
one comparison or by period) is rendered again (in any format, e.g. HTML from a
report written with ``--bin-counts``) and gated like a fresh comparison.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from ds_radar import __version__
from ds_radar.binning import ColumnKind
from ds_radar.compare import Comparison, Status, Thresholds, compare
from ds_radar.config import Config, read_config, read_weights
from ds_radar.history import ReportDiff, diff_reports, read_report
from ds_radar.periods import PeriodComparison, compare_periods
from ds_radar.readers import (
    align_inferred_dtypes,
    is_text_format,
    read_snapshot,
    snapshot_columns,
)
from ds_radar.render import to_html, to_markdown, to_text
from ds_radar.render_periods import periods_to_html, periods_to_markdown, periods_to_text
from ds_radar.report import (
    comparison_from_dict,
    periods_from_dict,
    periods_to_json,
    to_dict,
    to_json,
)

__all__ = ["main"]

_FORMATS = ("text", "markdown", "html", "json")
_SUFFIX_FORMAT = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".html": "html",
    ".htm": "html",
    ".json": "json",
}


class InputError(Exception):
    """A problem with the user's files or options, reported without a traceback."""


def _names(values: Sequence[str] | None) -> list[str]:
    """Flatten repeated and comma-separated column options."""
    out: list[str] = []
    for v in values or ():
        out += [name.strip() for name in v.split(",") if name.strip()]
    return out


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ds-radar",
        description=(
            "Compare a reference and a current snapshot of a table: per-column drift, "
            "schema changes, missing values, new categories and duplicate rows."
        ),
        epilog=(
            "Snapshots are CSV/TSV (optionally compressed) or Parquet. Column options take "
            "a name and can be repeated or given a comma-separated list. Exit status: 0 "
            "below the --fail-on status, 1 at or above it (of new and worsened findings "
            "with --fail-on-new), 2 on bad input."
        ),
    )
    p.add_argument(
        "reference", nargs="?", help="snapshot to compare against, e.g. the training data"
    )
    p.add_argument("current", nargs="?", help="new snapshot, e.g. today's batch")
    p.add_argument(
        "--from-report",
        metavar="FILE",
        help="render this JSON report (of one comparison or by period) again instead of "
        "comparing snapshots; HTML charts need a report written with --bin-counts",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    p.add_argument(
        "-c",
        "--config",
        metavar="FILE",
        help="JSON file with thresholds and per-column settings; options below add to it",
    )

    g = p.add_argument_group("columns")
    g.add_argument("--ignore", action="append", metavar="COL", help="leave out of every check")
    g.add_argument(
        "--keys",
        action="append",
        metavar="COL",
        help="columns that identify a row, for duplicates (replaces the config's keys)",
    )
    g.add_argument(
        "--categorical", action="append", metavar="COL", help="compare as categorical, e.g. codes"
    )
    g.add_argument("--numeric", action="append", metavar="COL", help="compare as numeric")
    g.add_argument(
        "--dates", action="append", metavar="COL", help="parse as timestamps (CSV input)"
    )

    g = p.add_argument_group("grading")
    g.add_argument(
        "--alpha",
        type=float,
        metavar="P",
        help="significance level that gates every threshold, overrides the config "
        f"(default: {Thresholds().alpha})",
    )
    g.add_argument(
        "--fail-on",
        choices=("warn", "drift", "never"),
        default="drift",
        help="exit with status 1 when the overall status is at least this (default: %(default)s)",
    )
    g.add_argument(
        "--weights",
        metavar="FILE",
        help="JSON object of column weights (e.g. feature importances): grade on the share "
        "of the weight that drifted instead of the worst column; merged into the config's",
    )
    g.add_argument(
        "--default-weight",
        type=float,
        metavar="W",
        help="weight of the columns without one, overrides the config; given alone, grades "
        "with equal weights (default: 1)",
    )
    g.add_argument(
        "--multivariate",
        action="store_true",
        help="also test whether a classifier can tell the snapshots apart, which sees changes "
        "in how columns relate; needs scikit-learn (pip install 'ds-radar[multivariate]')",
    )
    g.add_argument(
        "--previous",
        metavar="FILE",
        help="JSON report of the previous run; the report starts with what changed since it. "
        "A missing file is a first run: no comparison, with a note on stderr",
    )
    g.add_argument(
        "--fail-on-new",
        action="store_true",
        help="with --previous: apply --fail-on to new and worsened findings only "
        "(on a first run, every finding is new)",
    )

    g = p.add_argument_group("periods")
    g.add_argument(
        "--by-period",
        metavar="COL",
        help="compare the current snapshot one calendar period of this timestamp column at a "
        "time, to see when a change started",
    )
    g.add_argument(
        "--freq",
        default="D",
        metavar="F",
        help="period length for --by-period, a pandas period alias such as D, W, M or Q "
        "(default: %(default)s)",
    )
    g.add_argument(
        "--min-rows",
        type=int,
        default=100,
        metavar="N",
        help="with --by-period: compare only periods with at least this many rows "
        "(default: %(default)s)",
    )
    g.add_argument(
        "--against",
        choices=("reference", "previous", "season"),
        help="with --by-period: compare each period with the reference snapshot (default), "
        "with the previous compared period, which flags sudden changes but not slow trends, "
        "or with the period one season earlier (--season), which ignores a repeating pattern",
    )
    g.add_argument(
        "--season",
        type=int,
        metavar="N",
        help="with --against season: periods per season, e.g. 7 for days in a week",
    )

    g = p.add_argument_group("output")
    g.add_argument(
        "-f",
        "--format",
        choices=_FORMATS,
        help="report format (default: from the --output extension, else text)",
    )
    g.add_argument("-o", "--output", metavar="FILE", help="write the report here, not stdout")
    g.add_argument(
        "--title", default="ds-radar report", help="title of the Markdown and HTML reports"
    )
    g.add_argument(
        "--bin-counts",
        action="store_true",
        help="json format: store each column's bins and counts, so the report can be re-drawn "
        "or checked later without the snapshots",
    )
    g.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="text format: list every column, not only problems",
    )
    return p


def _read(path: str, dates: Sequence[str], skip: Sequence[str]) -> pd.DataFrame:
    try:
        return read_snapshot(path, dates=[c for c in dates if c not in skip], skip=skip)
    except OSError as e:
        raise InputError(f"cannot read {path}: {e.strerror or e}") from None
    except (ValueError, ImportError) as e:
        raise InputError(str(e)) from None


def _header(path: str) -> list[str]:
    try:
        return snapshot_columns(path)
    except OSError as e:
        raise InputError(f"cannot read {path}: {e.strerror or e}") from None
    except (ValueError, ImportError) as e:
        raise InputError(str(e)) from None


def _config(path: str | None) -> Config:
    if path is None:
        return Config()
    try:
        return read_config(path)
    except OSError as e:
        raise InputError(f"cannot read {path}: {e.strerror or e}") from None


def _weights(path: str) -> dict[str, float]:
    try:
        return read_weights(path)
    except OSError as e:
        raise InputError(f"cannot read {path}: {e.strerror or e}") from None


def _previous(path: str) -> dict[str, Any] | None:
    try:
        return read_report(path)
    except FileNotFoundError:
        return None
    except OSError as e:
        raise InputError(f"cannot read {path}: {e.strerror or e}") from None


def _stored(path: str) -> Comparison | PeriodComparison:
    try:
        report = read_report(path, periods=True)
        if report.get("mode") == "periods":
            return periods_from_dict(report)
        return comparison_from_dict(report)
    except OSError as e:
        raise InputError(f"cannot read {path}: {e.strerror or e}") from None
    except (KeyError, TypeError) as e:
        raise InputError(f"{path} is not a complete ds-radar report ({e!r})") from None


def _snapshot_options(args: argparse.Namespace) -> list[str]:
    """Options that only apply when the snapshots are compared."""
    given = {
        "--config": args.config,
        "--ignore": args.ignore,
        "--keys": args.keys,
        "--categorical": args.categorical,
        "--numeric": args.numeric,
        "--dates": args.dates,
        "--alpha": args.alpha,
        "--multivariate": args.multivariate,
        "--weights": args.weights,
        "--default-weight": args.default_weight,
        "--by-period": args.by_period,
    }
    return [flag for flag, value in given.items() if value not in (None, False)]


def _run(args: argparse.Namespace) -> Comparison | PeriodComparison:
    if args.from_report is not None:
        return _stored(args.from_report)
    cfg = _config(args.config)
    flags: dict[str, ColumnKind] = {}
    for c in _names(args.categorical):
        flags[c] = ColumnKind.CATEGORICAL
    for c in _names(args.numeric):
        if c in flags:
            raise InputError(f"column {c!r} is given as both --categorical and --numeric")
        flags[c] = ColumnKind.NUMERIC
    kinds = {**cfg.kinds, **flags}
    ignore = cfg.ignore + [c for c in _names(args.ignore) if c not in cfg.ignore]
    dates = cfg.dates + [c for c in _names(args.dates) if c not in cfg.dates]
    # the reference need not have the time column: it is left out of the checks
    current_dates = dates
    if args.by_period is not None and args.by_period not in dates:
        current_dates = [*dates, args.by_period]
    keys = _names(args.keys) or cfg.keys
    thresholds = cfg.thresholds
    if args.alpha is not None:
        thresholds = replace(thresholds, alpha=args.alpha)
    weights = cfg.weights
    if args.weights is not None or args.default_weight is not None:
        weights = {**(weights or {}), **({} if args.weights is None else _weights(args.weights))}
    default_weight = cfg.default_weight if args.default_weight is None else args.default_weight

    # ignored columns are left unread; compare checks every name against the
    # file headers instead. The time column is sliced on even when ignored.
    skip = [c for c in ignore if c != args.by_period]
    header = None
    if skip:
        header = list(dict.fromkeys([*_header(args.reference), *_header(args.current)]))
    reference = _read(args.reference, dates, skip)
    current = _read(args.current, current_dates, skip)
    if is_text_format(args.reference) and is_text_format(args.current):
        reference, current = align_inferred_dtypes(reference, current)
    options: dict[str, Any] = {
        "thresholds": thresholds,
        "overrides": cfg.overrides,
        "kinds": kinds,
        "ignore": ignore,
        "keys": keys,
        "multivariate": args.multivariate or cfg.multivariate,
        "weights": weights,
        "default_weight": default_weight,
        "header": header,
    }
    try:
        if args.by_period is not None:
            return compare_periods(
                reference,
                current,
                time_column=args.by_period,
                freq=args.freq,
                min_rows=args.min_rows,
                against=args.against or "reference",
                season=args.season,
                **options,
            )
        return compare(reference, current, **options)
    except ImportError as e:
        raise InputError(str(e)) from None


def _render(
    res: Comparison | PeriodComparison,
    diff: ReportDiff | None,
    fmt: str,
    args: argparse.Namespace,
) -> str:
    if isinstance(res, PeriodComparison):
        if fmt == "json":
            return periods_to_json(res, bins=args.bin_counts) + "\n"
        if fmt == "markdown":
            return periods_to_markdown(res, title=args.title)
        if fmt == "html":
            return periods_to_html(res, title=args.title)
        return periods_to_text(res, verbose=args.verbose)
    if fmt == "json":
        # the comparison alone, so this report can be the next run's --previous
        return to_json(res, bins=args.bin_counts) + "\n"
    if fmt == "markdown":
        return to_markdown(res, title=args.title, diff=diff)
    if fmt == "html":
        return to_html(res, title=args.title, diff=diff)
    return to_text(res, verbose=args.verbose, diff=diff)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.from_report is not None:
        if args.reference is not None:
            parser.error("--from-report replaces the two snapshots")
        unused = _snapshot_options(args)
        if unused:
            parser.error(f"{unused[0]} applies to a comparison of snapshots, not --from-report")
    elif args.current is None:
        parser.error("give a reference and a current snapshot, or --from-report FILE")
    if args.fail_on_new and args.previous is None:
        parser.error("--fail-on-new needs --previous")
    if args.by_period is not None and args.previous is not None:
        parser.error("--previous cannot be combined with --by-period")
    if args.against is not None and args.by_period is None:
        parser.error("--against needs --by-period")
    if (args.season is not None) != (args.against == "season"):
        parser.error("--against season and --season N go together")
    if args.season is not None and args.season < 1:
        parser.error(f"--season must be at least 1, got {args.season}")
    fmt = args.format
    if fmt is None:
        suffix = Path(args.output).suffix.lower() if args.output else ""
        fmt = _SUFFIX_FORMAT.get(suffix, "text")
    if args.bin_counts and fmt != "json":
        parser.error(f"--bin-counts applies to the json format, not {fmt}")
    try:
        # read before comparing: fail fast on a bad file, and allow --previous
        # and --output to be the same file
        previous = None if args.previous is None else _previous(args.previous)
        if args.previous is not None and previous is None:
            print(
                f"ds-radar: no previous report at {args.previous}; nothing to compare with",
                file=sys.stderr,
            )
        res = _run(args)
        if isinstance(res, PeriodComparison) and args.previous is not None:
            raise InputError(
                f"--previous cannot be used with {args.from_report}, a report by period"
            )
        diff = None
        if previous is not None and isinstance(res, Comparison):
            diff = diff_reports(previous, to_dict(res))
        report = _render(res, diff, fmt, args)
        if args.output:
            Path(args.output).write_text(report, encoding="utf-8")
            # keep the outcome visible in a CI log when the report goes to a file
            outcome = res.status.value
            if diff is not None:
                outcome += f" ({len(diff.regressions)} new or worse since the previous report)"
            print(f"ds-radar: {outcome}, report written to {args.output}", file=sys.stderr)
        else:
            sys.stdout.write(report)
    except (InputError, ValueError) as e:
        print(f"ds-radar: error: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"ds-radar: error: cannot write {args.output}: {e.strerror or e}", file=sys.stderr)
        return 2
    if args.fail_on == "never":
        return 0
    gated = res.status
    if args.fail_on_new and diff is not None:
        gated = diff.regression_status()
    return 1 if gated.rank >= Status(args.fail_on).rank else 0
