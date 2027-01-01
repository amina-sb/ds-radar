import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from synthetic import EXPECTED, customers, drifted

from ds_radar import compare
from ds_radar.cli import main
from ds_radar.readers import align_inferred_dtypes, read_snapshot
from ds_radar.report import to_dict

N = 5_000
Capture = pytest.CaptureFixture[str]


@pytest.fixture(scope="module")
def snapshots(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("snapshots")
    rng = np.random.default_rng(0)
    ref = customers(rng, N, 0, "2026-10-01")
    paths = {
        "ref": d / "ref.csv",
        "same": d / "same.csv",
        "drifted": d / "drifted.csv",
        "next": d / "next.csv",
    }
    ref.to_csv(paths["ref"], index=False)
    customers(rng, N, N, "2026-11-01").to_csv(paths["same"], index=False)
    drifted(rng, N, N, "2026-11-01").to_csv(paths["drifted"], index=False)
    # the batch after "drifted": the same known problems, plus income in cents
    batch = drifted(rng, N, 2 * N, "2026-12-01")
    batch["income"] *= 100
    batch.to_csv(paths["next"], index=False)
    return paths


def _run(args: list[object], capsys: Capture) -> tuple[int, str, str]:
    code = main([str(a) for a in args])
    out, err = capsys.readouterr()
    return code, out, err


def test_unchanged_snapshots_pass(snapshots: dict[str, Path], capsys: Capture) -> None:
    code, out, _ = _run([snapshots["ref"], snapshots["same"], "--dates", "signup_at"], capsys)
    assert code == 0
    assert out.startswith("status: OK\n")


def test_drift_fails_the_gate_and_lists_problems(
    snapshots: dict[str, Path], capsys: Capture
) -> None:
    code, out, _ = _run([snapshots["ref"], snapshots["drifted"], "--dates", "signup_at"], capsys)
    assert code == 1
    flagged = {line.split()[0] for line in out.splitlines()[3:]} - {"(table)"}
    assert flagged == set(EXPECTED)


@pytest.mark.parametrize(("fail_on", "expected"), [("never", 0), ("drift", 1), ("warn", 1)])
def test_fail_on(snapshots: dict[str, Path], capsys: Capture, fail_on: str, expected: int) -> None:
    args = [snapshots["ref"], snapshots["drifted"], "--fail-on", fail_on]
    assert _run(args, capsys)[0] == expected


def test_warn_alone_only_fails_with_fail_on_warn(tmp_path: Path, capsys: Capture) -> None:
    rng = np.random.default_rng(5)
    pd.DataFrame({"x": rng.normal(0, 1, 5_000)}).to_csv(tmp_path / "r.csv", index=False)
    pd.DataFrame({"x": rng.normal(0.4, 1, 5_000)}).to_csv(tmp_path / "c.csv", index=False)
    args = [tmp_path / "r.csv", tmp_path / "c.csv"]
    code, out, _ = _run(args, capsys)
    assert out.startswith("status: WARN")
    assert code == 0
    assert _run([*args, "--fail-on", "warn"], capsys)[0] == 1


def test_without_dates_a_csv_timestamp_is_an_identifier(
    snapshots: dict[str, Path], capsys: Capture
) -> None:
    _, out, _ = _run([snapshots["ref"], snapshots["same"], "-v"], capsys)
    line = next(x for x in out.splitlines() if x.startswith("signup_at"))
    assert "identifier-like" in line


def test_column_options(snapshots: dict[str, Path], capsys: Capture) -> None:
    args = [
        snapshots["ref"],
        snapshots["drifted"],
        "--ignore",
        "age,plan",
        "--ignore",
        "discount",
        "--keys",
        "customer_id",
        "--categorical",
        "n_orders",
        "-f",
        "json",
    ]
    code, out, _ = _run(args, capsys)
    data = json.loads(out)
    assert data["ignored"] == ["age", "plan", "discount"]
    assert data["duplicates"]["columns"] == ["customer_id"]
    assert set(data["summary"]["flagged"]) == {"device", "score"}
    n_orders = next(c for c in data["columns"] if c["column"] == "n_orders")
    assert n_orders["kind"] == "categorical"
    assert code == 1  # device and the removed column are still drift


def test_ignored_columns_are_left_unread(
    snapshots: dict[str, Path], capsys: Capture, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ds_radar.cli as cli

    loaded: list[list[str]] = []

    def spy(path: Path, **kwargs: Any) -> pd.DataFrame:
        df = read_snapshot(path, **kwargs)
        loaded.append([str(c) for c in df.columns])
        return df

    monkeypatch.setattr(cli, "read_snapshot", spy)
    ignore = ["device", "signup_at"]
    args = [snapshots["ref"], snapshots["drifted"], "--ignore", ",".join(ignore)]
    code, out, _ = _run([*args, "--dates", "signup_at", "-f", "json"], capsys)
    assert len(loaded) == 2
    assert all(not set(ignore) & set(cols) for cols in loaded)

    # the same report as comparing the whole tables with the columns ignored
    ref = pd.read_csv(snapshots["ref"], parse_dates=["signup_at"])
    cur = pd.read_csv(snapshots["drifted"], parse_dates=["signup_at"])
    ref, cur = align_inferred_dtypes(ref, cur)
    expected = to_dict(compare(ref, cur, ignore=ignore))
    assert json.loads(out) == json.loads(json.dumps(expected))
    assert code == 1


def test_alpha_is_passed_through(snapshots: dict[str, Path], capsys: Capture) -> None:
    _, out, _ = _run([snapshots["ref"], snapshots["same"], "--alpha", "0.2", "-f", "json"], capsys)
    assert json.loads(out)["thresholds"]["alpha"] == 0.2


def test_format_follows_output_suffix(
    snapshots: dict[str, Path], tmp_path: Path, capsys: Capture
) -> None:
    md = tmp_path / "report.md"
    code, out, err = _run([snapshots["ref"], snapshots["drifted"], "-o", md], capsys)
    assert code == 1
    assert out == ""
    assert err.strip() == f"ds-radar: drift, report written to {md}"
    assert md.read_text(encoding="utf-8").startswith("# ds-radar report\n")
    js = tmp_path / "report.json"
    _run([snapshots["ref"], snapshots["drifted"], "-o", js], capsys)
    assert json.loads(js.read_text(encoding="utf-8"))["status"] == "drift"
    page = tmp_path / "report.html"
    _run([snapshots["ref"], snapshots["drifted"], "-o", page, "--title", "Nightly"], capsys)
    text = page.read_text(encoding="utf-8")
    assert text.startswith("<!doctype html>") and "<h1>Nightly</h1>" in text


def test_html_to_stdout(snapshots: dict[str, Path], capsys: Capture) -> None:
    code, out, _ = _run([snapshots["ref"], snapshots["same"], "-f", "html"], capsys)
    assert code == 0
    assert out.startswith("<!doctype html>") and out.rstrip().endswith("</html>")


def test_reads_parquet(snapshots: dict[str, Path], tmp_path: Path, capsys: Capture) -> None:
    pytest.importorskip("pyarrow")
    for name in ("ref", "drifted"):
        df = pd.read_csv(snapshots[name], parse_dates=["signup_at"])
        df.to_parquet(tmp_path / f"{name}.parquet")
    args = [tmp_path / "ref.parquet", tmp_path / "drifted.parquet", "-v"]
    code, out, _ = _run(args, capsys)
    assert code == 1
    line = next(x for x in out.splitlines() if x.startswith("signup_at"))
    assert "datetime column" in line  # Parquet keeps the type, no --dates needed


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--ignore", "nope"], "neither snapshot"),
        (["--ignore", "device", "--keys", "device"], "cannot also be ignored"),
        (["--dates", "nope"], "no column"),
        (["--categorical", "age", "--numeric", "age"], "both --categorical and --numeric"),
        (["--alpha", "2"], "alpha"),
    ],
)
def test_bad_options_exit_2(
    snapshots: dict[str, Path], capsys: Capture, extra: list[str], message: str
) -> None:
    code, out, err = _run([snapshots["ref"], snapshots["same"], *extra], capsys)
    assert code == 2
    assert out == ""
    assert err.startswith("ds-radar: error:") and message in err


def test_missing_file_exits_2(tmp_path: Path, capsys: Capture) -> None:
    code, _, err = _run([tmp_path / "a.csv", tmp_path / "b.csv"], capsys)
    assert code == 2
    assert "cannot read" in err


def test_usage_error_exits_2() -> None:
    with pytest.raises(SystemExit) as e:
        main(["only-one.csv"])
    assert e.value.code == 2


def test_module_entry_point(snapshots: dict[str, Path]) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "ds_radar", str(snapshots["ref"]), str(snapshots["same"])],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith("status:")


def test_config_file(snapshots: dict[str, Path], tmp_path: Path, capsys: Capture) -> None:
    cfg = tmp_path / "radar.json"
    cfg.write_text(
        json.dumps(
            {
                "columns": {
                    # a known seasonal shift in age; the device rollout is expected
                    "age": {"psi_drift": 1.0, "ks_drift": 1.0},
                    "device": {"ignore": True},
                    "n_orders": {"kind": "categorical"},
                },
                "keys": ["customer_id"],
                "dates": ["signup_at"],
            }
        ),
        encoding="utf-8",
    )
    code, out, _ = _run([snapshots["ref"], snapshots["drifted"], "-c", cfg, "-f", "json"], capsys)
    data = json.loads(out)
    cols = {c["column"]: c for c in data["columns"]}
    assert cols["age"]["status"] == "warn"
    assert "device" not in cols and data["ignored"] == ["device"]
    assert cols["n_orders"]["kind"] == "categorical"
    assert cols["signup_at"]["skipped"] == "datetime column"
    assert data["duplicates"]["columns"] == ["customer_id"]
    assert code == 1  # plan and discount still drift

    # command-line options add to the config, and --alpha overrides it
    args = [
        snapshots["ref"],
        snapshots["drifted"],
        "-c",
        cfg,
        "--ignore",
        "plan",
        "--alpha",
        "0.05",
    ]
    data = json.loads(_run([*args, "-f", "json"], capsys)[1])
    assert data["ignored"] == ["device", "plan"]
    assert data["thresholds"]["alpha"] == 0.05


@pytest.fixture(scope="module")
def previous_report(snapshots: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("previous") / "drifted.json"
    code = main([str(snapshots["ref"]), str(snapshots["drifted"]), "-o", str(path)])
    assert code == 1 and path.exists()
    return path


def test_previous_report_adds_the_changes(
    snapshots: dict[str, Path], previous_report: Path, capsys: Capture
) -> None:
    args = [snapshots["ref"], snapshots["next"], "--previous", previous_report]
    code, out, _ = _run(args, capsys)
    assert code == 1  # without --fail-on-new the gate is still the overall status
    lines = out.splitlines()
    assert lines[2].startswith("since the previous report (DRIFT): 3 new, ")
    assert [line.split()[:2] for line in lines[4:7]] == [["new", "income"]] * 3

    for fmt, heading in [("markdown", "## Since the previous report"), ("html", "<h2>Since")]:
        assert heading in _run([*args, "-f", fmt], capsys)[1]
    # the JSON report stays a plain comparison, usable as the next --previous
    data = json.loads(_run([*args, "-f", "json"], capsys)[1])
    assert "Since" not in json.dumps(data) and data["status"] == "drift"


def test_previous_and_output_can_be_the_same_file(
    snapshots: dict[str, Path], previous_report: Path, tmp_path: Path, capsys: Capture
) -> None:
    rolling = tmp_path / "latest.json"
    rolling.write_bytes(previous_report.read_bytes())
    args = [snapshots["ref"], snapshots["next"], "--previous", rolling, "-o", rolling]
    _, _, err = _run(args, capsys)
    assert err.strip() == (
        f"ds-radar: drift (3 new or worse since the previous report), report written to {rolling}"
    )
    # the second run compares the batch with its own report
    _, _, err = _run(args, capsys)
    assert "(0 new or worse since the previous report)" in err


@pytest.mark.parametrize(
    ("current", "fail_on", "expected"),
    [
        ("drifted", "warn", 0),  # the same problems as before
        ("next", "drift", 1),  # income in cents is new, at drift
        ("next", "never", 0),
    ],
)
def test_fail_on_new_gates_on_regressions(
    snapshots: dict[str, Path],
    previous_report: Path,
    capsys: Capture,
    current: str,
    fail_on: str,
    expected: int,
) -> None:
    args = [snapshots["ref"], snapshots[current], "--previous", previous_report]
    code, out, _ = _run([*args, "--fail-on-new", "--fail-on", fail_on], capsys)
    assert out.startswith("status: DRIFT")
    assert code == expected


def test_fail_on_new_on_a_first_run_gates_on_everything(
    snapshots: dict[str, Path], tmp_path: Path, capsys: Capture
) -> None:
    args = [snapshots["ref"], snapshots["drifted"], "--previous", tmp_path / "none.json"]
    assert _run([*args, "--fail-on-new"], capsys)[0] == 1


def test_fail_on_new_needs_previous(snapshots: dict[str, Path], capsys: Capture) -> None:
    with pytest.raises(SystemExit) as e:
        main([str(snapshots["ref"]), str(snapshots["same"]), "--fail-on-new"])
    assert e.value.code == 2
    assert "--fail-on-new needs --previous" in capsys.readouterr().err


def test_missing_previous_report_is_a_first_run(
    snapshots: dict[str, Path], tmp_path: Path, capsys: Capture
) -> None:
    missing = tmp_path / "none.json"
    code, out, err = _run([snapshots["ref"], snapshots["drifted"], "--previous", missing], capsys)
    assert code == 1
    assert err.strip() == f"ds-radar: no previous report at {missing}; nothing to compare with"
    assert "since the previous report" not in out


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("{", "not valid JSON"),
        ('{"rows": []}', "not a ds-radar JSON report"),
        ('{"schema_version": 99, "table_findings": [], "columns": []}', "schema_version 99"),
    ],
)
def test_bad_previous_report_exits_2(
    snapshots: dict[str, Path], tmp_path: Path, capsys: Capture, content: str, message: str
) -> None:
    bad = tmp_path / "previous.json"
    bad.write_text(content, encoding="utf-8")
    code, out, err = _run([snapshots["ref"], snapshots["same"], "--previous", bad], capsys)
    assert code == 2
    assert out == ""
    assert err.startswith("ds-radar: error:") and message in err


def test_bad_config_exits_2(snapshots: dict[str, Path], tmp_path: Path, capsys: Capture) -> None:
    cfg = tmp_path / "radar.json"
    cfg.write_text('{"columns": {"agee": {"psi_drift": 0.5}}}', encoding="utf-8")
    code, _, err = _run([snapshots["ref"], snapshots["same"], "-c", cfg], capsys)
    assert code == 2
    assert "agee" in err
    code, _, err = _run([snapshots["ref"], snapshots["same"], "-c", tmp_path / "nope.json"], capsys)
    assert code == 2
    assert "cannot read" in err


@pytest.fixture(scope="module")
def broken_correlation(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    d = tmp_path_factory.mktemp("correlation")
    rng = np.random.default_rng(5)
    paths = (d / "ref.csv", d / "cur.csv")
    for path, rho in zip(paths, (0.8, -0.8), strict=True):
        x = rng.normal(size=3_000)
        y = rho * x + np.sqrt(1 - rho**2) * rng.normal(size=3_000)
        pd.DataFrame({"x": x, "y": y}).to_csv(path, index=False)
    return paths


def test_multivariate_flag_catches_a_broken_correlation(
    broken_correlation: tuple[Path, Path], capsys: Capture
) -> None:
    pytest.importorskip("sklearn")
    code, out, _ = _run(broken_correlation, capsys)
    assert code == 0 and "classifier" not in out
    code, out, _ = _run([*broken_correlation, "--multivariate"], capsys)
    assert code == 1
    assert out.startswith("status: DRIFT\n")
    assert "(table)  drift  classifier AUC" in out


def test_multivariate_from_the_config(
    broken_correlation: tuple[Path, Path], tmp_path: Path, capsys: Capture
) -> None:
    pytest.importorskip("sklearn")
    config = tmp_path / "radar.json"
    config.write_text(json.dumps({"multivariate": True, "thresholds": {"auc_drift": 0.99}}))
    code, out, _ = _run([*broken_correlation, "-c", config, "-f", "json"], capsys)
    report = json.loads(out)
    assert code == 0  # warn only: the AUC is below the raised drift level
    assert report["status"] == "warn" and report["multivariate"]["auc"] > 0.55


def test_multivariate_without_scikit_learn_exits_2(
    broken_correlation: tuple[Path, Path], capsys: Capture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "sklearn", None)
    monkeypatch.setitem(sys.modules, "sklearn.ensemble", None)
    code, _, err = _run([*broken_correlation, "--multivariate"], capsys)
    assert code == 2
    assert 'pip install "ds-radar[multivariate]"' in err


@pytest.fixture(scope="module")
def months(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("months")
    rng = np.random.default_rng(1)
    customers(rng, N, 0, "2026-10-01").to_csv(d / "ref.csv", index=False)
    november = customers(rng, 2_000, N, "2026-11-01")
    december = customers(rng, 2_000, N + 2_000, "2026-12-01")
    december["age"] += 8.0
    pd.concat([november, december]).to_csv(d / "cur.csv", index=False)
    pd.read_csv(d / "ref.csv").drop(columns="signup_at").to_csv(d / "untimed.csv", index=False)
    return {"ref": d / "ref.csv", "cur": d / "cur.csv", "untimed": d / "untimed.csv"}


def test_by_period_shows_when_a_column_started_to_drift(
    months: dict[str, Path], capsys: Capture
) -> None:
    args = [months["ref"], months["cur"], "--by-period", "signup_at", "--freq", "M"]
    code, out, _ = _run(args, capsys)
    assert code == 1
    lines = out.splitlines()
    assert lines[0] == "status: DRIFT (worst period); latest period 2026-12: DRIFT"
    assert "2 periods of 'M' by 'signup_at', 2 compared" in lines[1]
    age = next(line for line in lines if line.startswith("age"))
    assert age.split()[1] == ".D" and age.endswith("flagged since 2026-12")


def test_by_period_reads_an_ignored_time_column(months: dict[str, Path], capsys: Capture) -> None:
    args = [months["ref"], months["cur"], "--by-period", "signup_at", "--freq", "M"]
    code, out, _ = _run([*args, "--ignore", "signup_at,plan", "-f", "json"], capsys)
    data = json.loads(out)
    assert code == 1
    assert [p["label"] for p in data["periods"]] == ["2026-11", "2026-12"]
    assert data["periods"][1]["comparison"]["ignored"] == ["signup_at", "plan"]


def test_by_period_json_and_markdown(
    months: dict[str, Path], capsys: Capture, tmp_path: Path
) -> None:
    base = [months["ref"], months["cur"], "--by-period", "signup_at", "--freq", "M"]
    code, _, err = _run([*base, "--fail-on", "never", "-o", tmp_path / "r.json"], capsys)
    assert code == 0 and "ds-radar: drift, report written to" in err
    data = json.loads((tmp_path / "r.json").read_text())
    assert data["mode"] == "periods" and [p["label"] for p in data["periods"]] == [
        "2026-11",
        "2026-12",
    ]
    assert next(c for c in data["columns"] if c["column"] == "age")["onset"] == "2026-12"
    code, out, _ = _run([*base, "-f", "markdown", "--title", "By month"], capsys)
    assert out.startswith("# By month\n") and "| `age` | drift | 2026-12 | 1 |" in out


def test_bin_counts_go_into_the_json_report(
    snapshots: dict[str, Path], months: dict[str, Path], capsys: Capture
) -> None:
    args = [snapshots["ref"], snapshots["drifted"], "--dates", "signup_at", "-f", "json"]
    plain = json.loads(_run(args, capsys)[1])
    stored = json.loads(_run([*args, "--bin-counts"], capsys)[1])
    assert all(c["bins"] is None for c in plain["columns"])
    age = next(c for c in stored["columns"] if c["column"] == "age")
    assert sum(age["bins"]["reference"]) == age["n_reference"] - age["missing"]["missing_reference"]
    for c in stored["columns"]:
        c["bins"] = None
    assert stored == plain

    by_month = [months["ref"], months["cur"], "--by-period", "signup_at", "--freq", "M"]
    data = json.loads(_run([*by_month, "-f", "json", "--bin-counts"], capsys)[1])
    latest = data["periods"][-1]["comparison"]
    assert next(c for c in latest["columns"] if c["column"] == "age")["bins"] is not None


def test_bin_counts_need_the_json_format(snapshots: dict[str, Path], capsys: Capture) -> None:
    with pytest.raises(SystemExit) as e:
        main([str(snapshots["ref"]), str(snapshots["same"]), "--bin-counts", "-f", "markdown"])
    assert e.value.code == 2
    assert "--bin-counts applies to the json format" in capsys.readouterr().err


def test_by_period_rejects_previous(
    months: dict[str, Path], capsys: Capture, tmp_path: Path
) -> None:
    base = [str(months["ref"]), str(months["cur"]), "--by-period", "signup_at"]
    with pytest.raises(SystemExit) as e:
        main([*base, "--previous", str(tmp_path / "p.json")])
    assert e.value.code == 2
    assert "--previous cannot be combined with --by-period" in capsys.readouterr().err


def test_by_period_against_the_previous_period(
    months: dict[str, Path], capsys: Capture, tmp_path: Path
) -> None:
    args = [months["ref"], months["cur"], "--by-period", "signup_at", "--freq", "M"]
    code, out, _ = _run([*args, "--against", "previous", "-f", "json"], capsys)
    assert code == 1
    data = json.loads(out)
    assert data["against"] == "previous"
    assert [p["baseline"] for p in data["periods"]] == [None, "2026-11"]
    age = next(c for c in data["columns"] if c["column"] == "age")
    assert age["statuses"] == ["ok", "drift"]

    with pytest.raises(SystemExit) as e:
        main([str(months["ref"]), str(months["cur"]), "--against", "previous"])
    assert e.value.code == 2
    assert "--against needs --by-period" in capsys.readouterr().err


def test_by_period_against_the_same_period_a_season_earlier(
    months: dict[str, Path], capsys: Capture
) -> None:
    args = [months["ref"], months["cur"], "--by-period", "signup_at", "--freq", "M"]
    code, out, _ = _run([*args, "--against", "season", "--season", "1", "-f", "json"], capsys)
    assert code == 1
    data = json.loads(out)
    assert data["against"] == "season" and data["season"] == 1
    assert [p["baseline"] for p in data["periods"]] == [None, "2026-11"]

    for extra, message in [
        (["--against", "season"], "--against season and --season N go together"),
        (["--season", "7"], "--against season and --season N go together"),
        (["--against", "previous", "--season", "7"], "go together"),
        (["--against", "season", "--season", "0"], "--season must be at least 1"),
    ]:
        with pytest.raises(SystemExit) as e:
            main([*map(str, args), *extra])
        assert e.value.code == 2
        assert message in capsys.readouterr().err


def test_by_period_html(months: dict[str, Path], capsys: Capture, tmp_path: Path) -> None:
    out = tmp_path / "r.html"
    args = [months["ref"], months["cur"], "--by-period", "signup_at", "--freq", "M", "-o", out]
    code, _, _ = _run([*args, "--title", "By month"], capsys)
    assert code == 1
    page = out.read_text(encoding="utf-8")
    assert "<title>By month</title>" in page
    assert '<td class="cell drift"><a href="#period-1"' in page


def test_by_period_input_errors(months: dict[str, Path], capsys: Capture) -> None:
    base = [months["ref"], months["cur"]]
    code, _, err = _run([*base, "--by-period", "nope"], capsys)
    assert code == 2 and "cur.csv: no column(s) ['nope']" in err
    code, _, err = _run([*base, "--by-period", "signup_at", "--min-rows", "10000"], capsys)
    assert code == 2 and "no period of 'D' has at least 10000 rows" in err


def test_by_period_needs_no_time_column_in_the_reference(
    months: dict[str, Path], capsys: Capture
) -> None:
    args = [months["untimed"], months["cur"], "--by-period", "signup_at", "--freq", "M"]
    code, out, _ = _run([*args, "-v"], capsys)
    assert code == 1
    # neither compared nor reported as an added column
    assert not any(line.startswith("signup_at") for line in out.splitlines())
    assert "was added" not in out
    assert next(line for line in out.splitlines() if line.startswith("age")).split()[1] == ".D"


# ------------------------------------------------------------ --from-report


@pytest.fixture(scope="module")
def stored_report(snapshots: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("stored") / "report.json"
    args = [snapshots["ref"], snapshots["drifted"], "--dates", "signup_at", "--bin-counts"]
    main([str(a) for a in [*args, "--fail-on", "never", "-o", path]])
    return path


@pytest.mark.parametrize("fmt", ["text", "markdown", "html", "json"])
def test_from_report_renders_like_the_comparison(
    snapshots: dict[str, Path], stored_report: Path, capsys: Capture, fmt: str
) -> None:
    fresh = [snapshots["ref"], snapshots["drifted"], "--dates", "signup_at", "-f", fmt]
    if fmt == "json":
        fresh.append("--bin-counts")
    code, out, _ = _run(fresh, capsys)
    stored = [
        "--from-report",
        stored_report,
        "-f",
        fmt,
        *(["--bin-counts"] if fmt == "json" else []),
    ]
    assert _run(stored, capsys) == (code, out, "")
    assert code == 1


def test_from_report_with_previous_and_gate(
    snapshots: dict[str, Path], stored_report: Path, tmp_path: Path, capsys: Capture
) -> None:
    later = tmp_path / "next.json"
    main([str(snapshots["ref"]), str(snapshots["next"]), "--fail-on", "never", "-o", str(later)])
    capsys.readouterr()
    args = ["--from-report", later, "--previous", stored_report]
    code, out, _ = _run([*args, "--fail-on-new"], capsys)
    assert code == 1
    assert "since the previous report (DRIFT): 3 new, " in out
    assert _run([*args, "--fail-on", "never"], capsys)[0] == 0


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["ref.csv"], "--from-report replaces the two snapshots"),
        (["--alpha", "0.05"], "--alpha applies to a comparison of snapshots"),
        (["--by-period", "signup_at"], "--by-period applies to a comparison of snapshots"),
    ],
)
def test_from_report_rejects_snapshot_options(
    stored_report: Path, capsys: Capture, extra: list[str], message: str
) -> None:
    with pytest.raises(SystemExit) as e:
        main(["--from-report", str(stored_report), *extra])
    assert e.value.code == 2
    assert message in capsys.readouterr().err


def test_snapshots_or_a_report_are_required(capsys: Capture) -> None:
    with pytest.raises(SystemExit) as e:
        main(["ref.csv"])
    assert e.value.code == 2
    assert "give a reference and a current snapshot, or --from-report" in capsys.readouterr().err


@pytest.mark.parametrize("fmt", ["text", "markdown", "html", "json"])
@pytest.mark.parametrize("against", ["reference", "previous"])
def test_from_report_by_period_renders_like_the_comparison(
    months: dict[str, Path], tmp_path: Path, capsys: Capture, fmt: str, against: str
) -> None:
    base = [months["ref"], months["cur"], "--by-period", "signup_at", "--freq", "W"]
    base += ["--against", against]
    stored = tmp_path / "weekly.json"
    main([str(a) for a in [*base, "--bin-counts", "--fail-on", "never", "-o", stored]])
    capsys.readouterr()
    bins = ["--bin-counts"] if fmt == "json" else []
    fresh = _run([*base, "-f", fmt, "--fail-on", "warn", *bins], capsys)
    again = _run(["--from-report", stored, "-f", fmt, "--fail-on", "warn", *bins], capsys)
    assert again == fresh
    assert fresh[0] == 1


def test_from_report_by_period_rejects_previous(
    months: dict[str, Path], tmp_path: Path, capsys: Capture
) -> None:
    stored, single = tmp_path / "monthly.json", tmp_path / "single.json"
    args = [months["ref"], months["cur"], "--fail-on", "never"]
    main([str(a) for a in [*args, "--by-period", "signup_at", "--freq", "M", "-o", stored]])
    main([str(a) for a in [*args, "-o", single]])
    capsys.readouterr()
    code, out, err = _run(["--from-report", stored, "--previous", single], capsys)
    assert (code, out) == (2, "")
    assert "--previous cannot be used with" in err and "a report by period" in err


def test_from_report_of_an_incomplete_report_exits_2(tmp_path: Path, capsys: Capture) -> None:
    weekly = tmp_path / "weekly.json"
    weekly.write_text('{"schema_version": 1, "mode": "periods"}', encoding="utf-8")
    code, out, err = _run(["--from-report", weekly], capsys)
    assert (code, out) == (2, "")
    assert "is not a ds-radar JSON report" in err


@pytest.fixture(scope="module")
def moved_age(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Two snapshots in which only ``age`` drifts (by 0.6 sd)."""
    d = tmp_path_factory.mktemp("moved_age")
    rng = np.random.default_rng(5)
    ref = customers(rng, 3_000, 0, "2026-10-01")
    cur = customers(rng, 3_000, 3_000, "2026-11-01")
    cur["age"] += 0.6 * 11
    ref.to_csv(d / "ref.csv", index=False)
    cur.to_csv(d / "cur.csv", index=False)
    return d / "ref.csv", d / "cur.csv"


def test_weights_file_grades_by_weight(
    moved_age: tuple[Path, Path], tmp_path: Path, capsys: Capture
) -> None:
    base = [*moved_age, "--dates", "signup_at"]
    assert _run(base, capsys)[0] == 1
    weights = tmp_path / "importance.json"
    weights.write_text(json.dumps({"age": 0.02, "income": 0.5, "score": 0.48}), encoding="utf-8")
    code, out, _ = _run(
        [*base, "--weights", weights, "--default-weight", "0", "-f", "json"], capsys
    )
    assert code == 0
    assert json.loads(out)["table_findings"][-1]["value"] == pytest.approx(0.02)
    data = json.loads(_run([*base, "--weights", weights, "-f", "json"], capsys)[1])
    assert data["grading"] == "weighted"
    # without --default-weight 0 the other eight columns weigh 1 each
    assert {c["column"]: c["weight"] for c in data["columns"]}["plan"] == 1.0


def test_default_weight_alone_grades_with_equal_weights(
    moved_age: tuple[Path, Path], capsys: Capture
) -> None:
    # one drifted column out of eleven holds 9.1% of the weight, below the warn level
    args = [*moved_age, "--dates", "signup_at", "--default-weight", "1"]
    code, out, _ = _run(args, capsys)
    assert out.startswith("status: OK")
    assert code == 0


def test_weights_from_the_config_and_the_command_line(
    moved_age: tuple[Path, Path], tmp_path: Path, capsys: Capture
) -> None:
    cfg = tmp_path / "radar.json"
    cfg.write_text(
        json.dumps({"columns": {"age": {"weight": 0}}, "dates": ["signup_at"]}), encoding="utf-8"
    )
    code, out, _ = _run([*moved_age, "-c", cfg, "-f", "json"], capsys)
    assert json.loads(out)["status"] == "ok" and code == 0
    # a weights file wins over the config for the columns it names
    weights = tmp_path / "w.json"
    weights.write_text(json.dumps({"age": 9}), encoding="utf-8")
    assert _run([*moved_age, "-c", cfg, "--weights", weights], capsys)[0] == 1


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("[1, 2]", "must be a JSON object"),
        ('{"age": -1}', "weight of 'age' must be a non-negative number"),
        ("{age: 1}", "invalid JSON"),
    ],
)
def test_bad_weights_file_exits_2(
    moved_age: tuple[Path, Path], tmp_path: Path, capsys: Capture, content: str, message: str
) -> None:
    weights = tmp_path / "w.json"
    weights.write_text(content, encoding="utf-8")
    code, _, err = _run([*moved_age, "--weights", weights], capsys)
    assert code == 2 and message in err


def test_unknown_column_in_the_weights_exits_2(
    moved_age: tuple[Path, Path], tmp_path: Path, capsys: Capture
) -> None:
    weights = tmp_path / "w.json"
    weights.write_text('{"agee": 1}', encoding="utf-8")
    code, _, err = _run([*moved_age, "--weights", weights], capsys)
    assert code == 2 and "in neither snapshot" in err


def test_fail_on_new_follows_the_weighted_status(
    moved_age: tuple[Path, Path], tmp_path: Path, capsys: Capture
) -> None:
    weights = tmp_path / "w.json"
    weights.write_text(json.dumps({"age": 0.02, "income": 0.98}), encoding="utf-8")
    ref, cur = moved_age
    previous = tmp_path / "previous.json"
    # the previous run compared the reference with itself: nothing was flagged
    _run([ref, ref, "--dates", "signup_at", "-o", previous], capsys)
    args = [ref, cur, "--dates", "signup_at", "--weights", weights, "--default-weight", "0"]
    code, out, _ = _run([*args, "--previous", previous, "--fail-on-new"], capsys)
    assert "new" in out and "age" in out  # the drift on age is reported as new
    assert code == 0
