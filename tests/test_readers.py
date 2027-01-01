from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ds_radar import compare
from ds_radar.readers import (
    align_inferred_dtypes,
    is_text_format,
    read_snapshot,
    snapshot_columns,
)


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_reads_csv_and_tsv(tmp_path: Path) -> None:
    csv = read_snapshot(_write(tmp_path / "a.csv", "x,y\n1,a\n2,b\n"))
    tsv = read_snapshot(_write(tmp_path / "a.tsv", "x\ty\n1\ta\n2\tb\n"))
    pd.testing.assert_frame_equal(csv, tsv)
    assert csv["x"].tolist() == [1, 2]


def test_reads_compressed_csv(tmp_path: Path) -> None:
    df = pd.DataFrame({"x": [1.5, 2.5], "y": ["a", "b"]})
    df.to_csv(tmp_path / "a.csv.gz", index=False)
    pd.testing.assert_frame_equal(read_snapshot(tmp_path / "a.csv.gz"), df)


def test_reads_parquet_with_types(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    df = pd.DataFrame(
        {"n": pd.array([1, None, 3], dtype="Int64"), "t": pd.date_range("2026-01-01", periods=3)}
    )
    df.to_parquet(tmp_path / "a.parquet")
    out = read_snapshot(tmp_path / "a.parquet")
    assert out["n"].dtype == "Int64"
    assert pd.api.types.is_datetime64_any_dtype(out["t"])


def test_parses_requested_date_columns(tmp_path: Path) -> None:
    path = _write(tmp_path / "a.csv", "t,x\n2026-11-01,1\n2026-11-02 08:30,2\n")
    assert read_snapshot(path)["t"].dtype.kind != "M"
    assert read_snapshot(path, dates=["t"])["t"].dtype.kind == "M"


def test_bad_date_column_and_unknown_names_raise(tmp_path: Path) -> None:
    path = _write(tmp_path / "a.csv", "t,x\nsoon,1\n")
    with pytest.raises(ValueError, match="not a date column"):
        read_snapshot(path, dates=["t"])
    with pytest.raises(ValueError, match="no column"):
        read_snapshot(path, dates=["when"])


def test_unsupported_suffix(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported file type '.xlsx'"):
        read_snapshot(tmp_path / "a.xlsx")


@pytest.mark.parametrize(
    ("name", "text"),
    [("a.csv", True), ("a.CSV.gz", True), ("a.tsv", True), ("a.parquet", False), ("a.pq", False)],
)
def test_is_text_format(name: str, text: bool) -> None:
    assert is_text_format(name) is text


def test_blank_in_one_csv_is_not_a_type_change(tmp_path: Path) -> None:
    ref = read_snapshot(_write(tmp_path / "r.csv", "n,s\n" + "1,a\n2,b\n3,c\n" * 50))
    cur = read_snapshot(_write(tmp_path / "c.csv", "n,s\n" + "1,a\n,b\n3,c\n2,a\n" * 40))
    assert (ref["n"].dtype.kind, cur["n"].dtype.kind) == ("i", "f")
    assert compare(ref, cur).schema.dtype_changes  # what the alignment prevents
    ref, cur = align_inferred_dtypes(ref, cur)
    res = compare(ref, cur)
    assert res.schema.dtype_changes == []
    assert res.column("n").missing.missing_current == 40


def test_real_float_values_keep_the_type_change() -> None:
    ref = pd.DataFrame({"n": [1, 2, 3]})
    cur = pd.DataFrame({"n": [1.5, np.nan, 3.0]})
    a, b = align_inferred_dtypes(ref, cur)
    assert a["n"].dtype == "int64"
    assert b["n"].dtype == "float64"


def test_alignment_does_not_modify_its_inputs() -> None:
    ref = pd.DataFrame({"n": [1, 2, 3]})
    cur = pd.DataFrame({"n": [1.0, np.nan, 3.0]})
    a, _ = align_inferred_dtypes(ref, cur)
    assert a["n"].dtype == "float64"
    assert ref["n"].dtype == "int64"


def test_parse_errors_name_the_file(tmp_path: Path) -> None:
    path = _write(tmp_path / "bad.csv", "a,b\n1,2\n3,4,5,6\n")
    with pytest.raises(ValueError, match=r"bad\.csv: cannot parse: .*Expected 2 fields"):
        read_snapshot(path)


def test_corrupt_parquet_names_the_file(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    path = _write(tmp_path / "bad.parquet", "not parquet")
    with pytest.raises(ValueError, match=r"bad\.parquet: cannot parse"):
        read_snapshot(path)


def test_snapshot_columns_reads_only_the_header(tmp_path: Path) -> None:
    # the second row would fail to parse, so a full read cannot be what answers
    path = _write(tmp_path / "a.csv", "x,y,x\n1,2,3\n4,5,6,7,8\n")
    assert snapshot_columns(path) == ["x", "y", "x.1"]
    assert snapshot_columns(_write(tmp_path / "a.tsv", "p\tq\n1\t2\n")) == ["p", "q"]


def test_snapshot_columns_of_parquet_leave_out_the_index(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    df = pd.DataFrame({"a": [1, 2], "b": ["u", "v"]}, index=pd.Index([7, 8], name="id"))
    df.to_parquet(tmp_path / "named.parquet")
    df.reset_index(drop=True).to_parquet(tmp_path / "range.parquet")
    assert snapshot_columns(tmp_path / "named.parquet") == ["a", "b"]
    assert snapshot_columns(tmp_path / "range.parquet") == ["a", "b"]


def test_snapshot_columns_errors_name_the_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"empty\.csv: cannot parse"):
        snapshot_columns(_write(tmp_path / "empty.csv", ""))
    with pytest.raises(ValueError, match="unsupported file type '.json'"):
        snapshot_columns(tmp_path / "a.json")


def test_skipped_csv_columns_are_left_unread(tmp_path: Path) -> None:
    # "note" holds text in the first row and a number in the second: read, it
    # would become an object column; unread, nothing about it is parsed
    path = _write(tmp_path / "a.csv", "x,note,t\n1,a b,2026-11-01\n2,7,2026-11-02\n")
    full = read_snapshot(path, dates=["t"])
    out = read_snapshot(path, dates=["t"], skip=["note", "not-a-column"])
    pd.testing.assert_frame_equal(out, full.drop(columns="note"))


def test_skipping_a_repeated_csv_header_keeps_its_copy(tmp_path: Path) -> None:
    path = _write(tmp_path / "a.csv", "x,y,x\n1,2,3\n")
    assert read_snapshot(path, skip=["x"]).columns.tolist() == ["y", "x.1"]
    assert read_snapshot(path, skip=["x.1"]).columns.tolist() == ["x", "y"]


def test_skipped_parquet_columns_are_left_unread(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    df = pd.DataFrame(
        {"a": [1, 2], "blob": ["u" * 100, "v"], "t": pd.date_range("2026-01-01", periods=2)},
        index=pd.Index([7, 8], name="id"),
    )
    df.to_parquet(tmp_path / "a.parquet")
    out = read_snapshot(tmp_path / "a.parquet", skip=["blob"])
    pd.testing.assert_frame_equal(out, df.drop(columns="blob"))


def test_skipped_date_column_is_reported_missing(tmp_path: Path) -> None:
    path = _write(tmp_path / "a.csv", "t,x\n2026-11-01,1\n")
    with pytest.raises(ValueError, match=r"no column\(s\) \['t'\]"):
        read_snapshot(path, dates=["t"], skip=["t"])
