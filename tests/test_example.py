"""End-to-end run of the bundled example in ``examples/`` through the command line."""

import importlib.util
import json
import re
import shlex
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

from ds_radar.cli import main

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
DATA = EXAMPLES / "data"
README = (ROOT / "README.md").read_text(encoding="utf-8")
FILES = ("applications_2026-10.csv", "applications_2026-11.csv")


def _quickstart() -> tuple[list[str], str]:
    """Arguments of the README's quickstart command and the output shown under it."""
    section = README.split("## Quickstart", 1)[1].split("\n## ", 1)[0]
    command = re.search(r"```bash\n(.*?)```", section, flags=re.S)
    output = re.search(r"```text\n(.*?)```", section, flags=re.S)
    assert command and output
    argv = shlex.split(command.group(1).replace("\\\n", " "))
    assert argv[0] == "ds-radar"
    return argv[1:], output.group(1)


def _generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("make_example", EXAMPLES / "make_example.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def at_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)


def test_committed_data_matches_its_generator(tmp_path: Path) -> None:
    _generator().write(tmp_path)
    for name in FILES:
        pd.testing.assert_frame_equal(
            pd.read_csv(DATA / name), pd.read_csv(tmp_path / name), obj=name
        )


def test_readme_output_is_what_the_command_prints(
    at_root: None, capsys: pytest.CaptureFixture[str]
) -> None:
    argv, shown = _quickstart()
    code = main(argv)
    out, err = capsys.readouterr()
    assert err == ""
    assert out == shown
    assert code == 1


def test_every_injected_change_is_found(at_root: None, capsys: pytest.CaptureFixture[str]) -> None:
    argv, _ = _quickstart()
    main([*argv, "-f", "json"])
    report = json.loads(capsys.readouterr().out)
    statuses = {c["column"]: c["status"] for c in report["columns"]}
    assert statuses == {
        "application_id": "ok",
        "submitted_at": "ok",
        "state": "ok",
        "channel": "warn",
        "employment_type": "drift",
        "annual_income": "drift",
        "credit_score": "warn",
        "loan_amount": "ok",
        "term_months": "ok",
    }
    skipped = {c["column"]: c["skipped"] for c in report["columns"] if c["skipped"]}
    assert skipped["submitted_at"] == "datetime column"
    assert skipped["application_id"].startswith("identifier-like")
    assert report["duplicates"]["columns"] == ["application_id"]
    assert [f["check"] for f in report["table_findings"] if f["status"] != "ok"] == ["duplicates"]


def test_html_report_of_the_example(
    at_root: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv, _ = _quickstart()
    out = tmp_path / "report.html"
    assert main([*argv, "-o", str(out), "--fail-on", "never"]) == 0
    assert capsys.readouterr().err.strip() == f"ds-radar: drift, report written to {out}"
    page = out.read_text(encoding="utf-8")
    assert page.count('<svg class="dist"') == 7  # every column but the two skipped ones
    assert "&#x27;gig&#x27;" in page
