import numpy as np
import pandas as pd
import pytest
from synthetic import EXPECTED, customers, drifted

from ds_radar import Comparison, compare
from ds_radar.render import _md, to_markdown, to_text


@pytest.fixture(scope="module")
def drifted_comparison() -> Comparison:
    rng = np.random.default_rng(0)
    return compare(customers(rng, 5_000, 0, "2026-10-01"), drifted(rng, 5_000, 5_000, "2026-11-01"))


@pytest.fixture(scope="module")
def clean_comparison() -> Comparison:
    rng = np.random.default_rng(1)
    return compare(
        customers(rng, 5_000, 0, "2026-10-01"), customers(rng, 5_000, 5_000, "2026-11-01")
    )


def test_text_lists_only_problems(drifted_comparison: Comparison) -> None:
    text = to_text(drifted_comparison)
    lines = text.splitlines()
    assert lines[0] == "status: DRIFT"
    assert "5 of 10 columns flagged (4 drift, 1 warn), 2 skipped" in lines[1]
    body = [line.split()[0] for line in lines[3:]]
    assert body[:2] == ["(table)", "(table)"]
    assert set(body[2:]) == set(EXPECTED)
    assert body[-1] == "score"  # the only warn sorts after every drift
    assert "income" not in text


def test_verbose_text_lists_every_column(drifted_comparison: Comparison) -> None:
    text = to_text(drifted_comparison, verbose=True)
    assert "income" in text
    assert "skipped: datetime column" in text


def test_clean_text_is_two_lines(clean_comparison: Comparison) -> None:
    assert to_text(clean_comparison).splitlines() == [
        "status: OK",
        "rows: 5000 reference, 5000 current; 0 of 11 columns flagged, 2 skipped",
    ]


def test_markdown_sections(drifted_comparison: Comparison) -> None:
    md = to_markdown(drifted_comparison, title="Nightly customers")
    assert md.startswith("# Nightly customers\n\n**Status: DRIFT**")
    assert "## Flagged columns" in md
    table = [line for line in md.splitlines() if line.startswith("| `")]
    assert len(table) == len(drifted_comparison.columns)
    assert table[0].split("|")[3].strip() == "drift"
    assert "### `plan` - drift" in md
    assert "- **drift** column 'legacy_flag' was removed" in md
    assert "| `signup_at` | - | ok |" in md  # kind is meaningless for a skipped column
    assert "| `device` | categorical | drift | 7.304 |  | 0.0% -> 0.0% | column became" in md


def test_markdown_rows_have_a_fixed_number_of_cells(drifted_comparison: Comparison) -> None:
    md = to_markdown(drifted_comparison)
    rows = [line for line in md.splitlines() if line.startswith("| ")]
    assert {line.replace("\\|", "").count("|") for line in rows} == {8}


def test_clean_markdown_has_no_flagged_section(clean_comparison: Comparison) -> None:
    assert "## Flagged columns" not in to_markdown(clean_comparison)


def test_markdown_escapes_pipes_in_names_and_lists_vanished() -> None:
    ref = pd.DataFrame({"a|b": ["x", "y", "z"] * 200})
    cur = pd.DataFrame({"a|b": ["x"] * 300 + ["w"] * 300})
    md = to_markdown(compare(ref, cur, ignore=[]))
    assert "`a\\|b`" in md
    assert "- vanished categories: 'y', 'z'" in md


def test_md_escape() -> None:
    assert _md("a|b\nc\\d") == "a\\|b c\\\\d"
