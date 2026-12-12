"""``ds-radar`` command: compare two snapshot files and gate on the result.

The report goes to stdout or ``--output``. The exit status lets the command
stop a pipeline:

* ``0`` - the overall status is below ``--fail-on``
* ``1`` - the overall status is at or above ``--fail-on``
* ``2`` - bad arguments or unreadable input
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pandas as pd

from ds_radar import __version__
from ds_radar.compare import Comparison, Status, Thresholds, compare
from ds_radar.readers import align_inferred_dtypes, is_text_format, read_snapshot
from ds_radar.render import to_markdown, to_text
from ds_radar.report import to_json

__all__ = ["main"]

_FORMATS = ("text", "markdown", "json")
_SUFFIX_FORMAT = {".md": "markdown", ".markdown": "markdown", ".json": "json"}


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
            "below the --fail-on status, 1 at or above it, 2 on bad input."
        ),
    )
    p.add_argument("reference", help="snapshot to compare against, e.g. the training data")
    p.add_argument("current", help="new snapshot, e.g. today's batch")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    g = p.add_argument_group("columns")
    g.add_argument("--ignore", action="append", metavar="COL", help="leave out of every check")
    g.add_argument(
        "--keys", action="append", metavar="COL", help="columns that identify a row (duplicates)"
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
        help=f"significance level that gates every threshold (default: {Thresholds().alpha})",
    )
    g.add_argument(
        "--fail-on",
        choices=("warn", "drift", "never"),
        default="drift",
        help="exit with status 1 when the overall status is at least this (default: %(default)s)",
    )

    g = p.add_argument_group("output")
    g.add_argument(
        "-f",
        "--format",
        choices=_FORMATS,
        help="report format (default: from the --output extension, else text)",
    )
    g.add_argument("-o", "--output", metavar="FILE", help="write the report here, not stdout")
    g.add_argument("--title", default="ds-radar report", help="title of the Markdown report")
    g.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="text format: list every column, not only problems",
    )
    return p


def _read(path: str, dates: Sequence[str]) -> pd.DataFrame:
    try:
        return read_snapshot(path, dates=dates)
    except OSError as e:
        raise InputError(f"cannot read {path}: {e.strerror or e}") from None
    except (ValueError, ImportError) as e:
        raise InputError(str(e)) from None
    except pd.errors.ParserError as e:
        raise InputError(f"cannot parse {path}: {e}") from None


def _run(args: argparse.Namespace) -> Comparison:
    kinds = {c: "categorical" for c in _names(args.categorical)}
    for c in _names(args.numeric):
        if c in kinds:
            raise InputError(f"column {c!r} is given as both --categorical and --numeric")
        kinds[c] = "numeric"
    dates = _names(args.dates)
    thresholds = Thresholds()
    if args.alpha is not None:
        thresholds = replace(thresholds, alpha=args.alpha)

    reference = _read(args.reference, dates)
    current = _read(args.current, dates)
    if is_text_format(args.reference) and is_text_format(args.current):
        reference, current = align_inferred_dtypes(reference, current)
    keys = _names(args.keys) or None
    return compare(
        reference,
        current,
        thresholds=thresholds,
        kinds=kinds,
        ignore=_names(args.ignore),
        keys=keys,
    )


def _render(res: Comparison, fmt: str, args: argparse.Namespace) -> str:
    if fmt == "json":
        return to_json(res) + "\n"
    if fmt == "markdown":
        return to_markdown(res, title=args.title)
    return to_text(res, verbose=args.verbose)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    fmt = args.format
    if fmt is None:
        suffix = Path(args.output).suffix.lower() if args.output else ""
        fmt = _SUFFIX_FORMAT.get(suffix, "text")
    try:
        res = _run(args)
        report = _render(res, fmt, args)
        if args.output:
            Path(args.output).write_text(report, encoding="utf-8")
            # keep the outcome visible in a CI log when the report goes to a file
            print(f"ds-radar: {res.status.value}, report written to {args.output}", file=sys.stderr)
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
    return 1 if res.status.rank >= Status(args.fail_on).rank else 0
