"""Read snapshot files for the command-line tool.

CSV (optionally compressed) and Parquet are supported. Parquet files carry
their column types; CSV types are inferred by pandas from each file on its
own, which :func:`align_inferred_dtypes` corrects for when two CSV snapshots
are compared.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

__all__ = ["align_inferred_dtypes", "is_text_format", "read_snapshot", "snapshot_columns"]

_PARQUET = (".parquet", ".pq")
_TEXT = {".csv": ",", ".tsv": "\t", ".txt": ","}
_COMPRESSION = (".gz", ".bz2", ".zip", ".xz", ".zst")


def _base_suffix(path: Path) -> str:
    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] in _COMPRESSION:
        suffixes.pop()
    return suffixes[-1] if suffixes else ""


def is_text_format(path: str | Path) -> bool:
    """Whether column types in this file are inferred rather than stored."""
    return _base_suffix(Path(path)) in _TEXT


def _parquet_error(path: Path, e: Exception) -> Exception:
    if isinstance(e, ImportError):
        return ImportError("reading Parquet needs pyarrow: pip install 'ds-radar[parquet]'")
    return ValueError(f"{path}: cannot parse: {e}")


def _parquet_columns(path: Path) -> list[str]:
    import pyarrow.parquet as pq

    schema = pq.read_schema(path)
    # pandas stores a named index as a column and restores it as the index
    meta = schema.pandas_metadata or {}
    index = {c for c in meta.get("index_columns", []) if isinstance(c, str)}
    return [c for c in schema.names if c not in index]


def _csv_columns(path: Path, sep: str) -> list[str]:
    try:
        return [str(c) for c in pd.read_csv(path, sep=sep, nrows=0).columns]
    except ValueError as e:  # includes pandas' EmptyDataError
        raise ValueError(f"{path}: cannot parse: {e}") from None


def snapshot_columns(path: str | Path) -> list[str]:
    """Column names of a snapshot, read from its header or Parquet schema only.

    The names are those :func:`read_snapshot` gives the columns, including
    pandas' renaming of repeated CSV headers (``a``, ``a.1``).
    """
    path = Path(path)
    suffix = _base_suffix(path)
    if suffix in _PARQUET:
        try:
            return _parquet_columns(path)
        except (ImportError, ValueError) as e:  # includes pyarrow's ArrowInvalid
            raise _parquet_error(path, e) from None
    if suffix in _TEXT:
        return _csv_columns(path, _TEXT[suffix])
    raise ValueError(f"{path}: unsupported file type {suffix or '(none)'!r}; use CSV or Parquet")


def read_snapshot(
    path: str | Path,
    *,
    dates: Sequence[str] = (),
    skip: Sequence[str] = (),
) -> pd.DataFrame:
    """Read a CSV/TSV (plain or compressed) or Parquet snapshot.

    ``dates`` names CSV columns to parse as timestamps, so they are recognised
    as datetime columns instead of being compared as text. Parquet timestamps
    need no help. Reading Parquet requires ``pyarrow``.

    ``skip`` names columns to leave unread, so they never take memory or
    parsing time. Names that are not in the file are not an error here; the
    caller checks them against :func:`snapshot_columns`.
    """
    path = Path(path)
    suffix = _base_suffix(path)
    skipped = set(skip)
    if suffix in _PARQUET:
        try:
            columns = None
            if skipped:
                columns = [c for c in _parquet_columns(path) if c not in skipped]
            df = pd.read_parquet(path, columns=columns)
        except (ImportError, ValueError) as e:  # includes pyarrow's ArrowInvalid
            raise _parquet_error(path, e) from None
        missing = sorted(set(dates) - set(map(str, df.columns)))
        if missing:
            raise ValueError(f"{path}: no column(s) {missing}")
        for c in dates:
            df[c] = pd.to_datetime(df[c])
        return df
    if suffix in _TEXT:
        sep = _TEXT[suffix]
        usecols = None
        if skipped:
            # positions, not names: a repeated header is read as a, a.1, and
            # skipping "a" must leave "a.1"
            header = _csv_columns(path, sep)
            usecols = [i for i, c in enumerate(header) if c not in skipped]
        try:
            df = pd.read_csv(path, sep=sep, low_memory=False, usecols=usecols)
        except ValueError as e:  # includes pandas' ParserError
            raise ValueError(f"{path}: cannot parse: {e}") from None
        missing = sorted(set(dates) - set(df.columns))
        if missing:
            raise ValueError(f"{path}: no column(s) {missing}")
        for c in dates:
            try:
                df[c] = pd.to_datetime(df[c], format="mixed")
            except (ValueError, TypeError) as e:
                raise ValueError(f"{path}: column {c!r} is not a date column: {e}") from None
        return df
    raise ValueError(f"{path}: unsupported file type {suffix or '(none)'!r}; use CSV or Parquet")


def align_inferred_dtypes(
    reference: pd.DataFrame, current: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Undo type differences that come from CSV inference, not from the data.

    pandas reads an integer column as ``int64`` unless the file has a blank in
    it, in which case it becomes ``float64``. Two CSV snapshots of the same
    integer column then differ in type whenever only one of them has a missing
    value, which the schema diff would report. When one snapshot has ``int64``
    and the other ``float64`` holding only whole numbers, the integer side is
    cast to ``float64``. Any other difference is left for the schema diff.
    """
    reference = reference.copy()
    current = current.copy()
    for c in set(reference.columns) & set(current.columns):
        ref, cur = reference[c], current[c]
        pair = {ref.dtype.kind, cur.dtype.kind}
        if pair != {"i", "f"}:
            continue
        floats = ref if ref.dtype.kind == "f" else cur
        values = floats.dropna()
        if (values == values.round()).all():
            if ref.dtype.kind == "i":
                reference[c] = ref.astype("float64")
            else:
                current[c] = cur.astype("float64")
    return reference, current
