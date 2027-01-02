import re

import numpy as np
import pandas as pd
import pytest
from html_check import assert_self_contained, check_tags
from synthetic import EXPECTED, customers, drifted

from ds_radar import (
    Comparison,
    FindingChange,
    ReportDiff,
    Status,
    Thresholds,
    compare,
    diff_reports,
)
from ds_radar.binning import bin_columns
from ds_radar.render import MAX_CHART_BINS, _bin_labels, _edge, _md, to_html, to_markdown, to_text
from ds_radar.report import to_dict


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


@pytest.fixture(scope="module")
def next_batch() -> tuple[Comparison, ReportDiff]:
    """The batch after synthetic.drifted, with its diff against that batch's report.

    The age shift is fixed, the score shift doubles and income arrives in
    cents (the same batches as the end-to-end test in test_history.py).
    """
    rng = np.random.default_rng(0)
    reference = customers(rng, 5_000, 0, "2026-10-01")
    batch1 = drifted(rng, 5_000, 5_000, "2026-11-01")
    batch2 = drifted(rng, 5_000, 10_000, "2026-12-01")
    batch2["age"] = (batch2["age"] - 0.5 * 11).round()
    batch2["score"] += 0.4
    batch2["income"] *= 100
    current = compare(reference, batch2)
    return current, diff_reports(to_dict(compare(reference, batch1)), to_dict(current))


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


def test_text_opens_with_the_changes_since_the_previous_report(
    next_batch: tuple[Comparison, ReportDiff],
) -> None:
    current, diff = next_batch
    lines = to_text(current, diff=diff).splitlines()
    assert lines[1].endswith("5 of 10 columns flagged (5 drift), 2 skipped")
    assert lines[2] == (
        "since the previous report (DRIFT): 3 new, 2 worse, 7 unchanged, 2 resolved"
    )
    changes = [line.split()[:5] for line in lines[4:11]]
    assert changes == [
        ["new", "income", "psi", "ok", "->"],
        ["new", "income", "ks", "ok", "->"],
        ["new", "income", "out_of_range", "ok", "->"],
        ["worse", "score", "psi", "warn", "->"],
        ["worse", "score", "ks", "warn", "->"],
        ["resolved", "age", "psi", "drift", "->"],
        ["resolved", "age", "ks", "drift", "->"],
    ]
    assert lines[11] == ""
    assert lines[12].startswith("(table)")


def test_text_diff_of_two_clean_reports(clean_comparison: Comparison) -> None:
    report = to_dict(clean_comparison)
    text = to_text(clean_comparison, diff=diff_reports(report, report))
    assert text.splitlines()[2:] == [
        "since the previous report (OK): nothing flagged in either report"
    ]


def test_text_marks_absent_findings(clean_comparison: Comparison) -> None:
    diff = ReportDiff(
        Status.WARN,
        Status.OK,
        [
            FindingChange("gone", "psi", Status.WARN, None, "PSI 0.150, p<0.001"),
            FindingChange(None, "duplicates", Status.WARN, Status.OK, "duplicate rows 0.00%"),
        ],
    )
    lines = to_text(clean_comparison, diff=diff).splitlines()
    assert lines[2] == "since the previous report (WARN): 2 resolved"
    assert lines[4:] == [
        "resolved  gone     psi         warn -> -   PSI 0.150, p<0.001",
        "resolved  (table)  duplicates  warn -> ok  duplicate rows 0.00%",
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


def test_markdown_diff_section(next_batch: tuple[Comparison, ReportDiff]) -> None:
    current, diff = next_batch
    md = to_markdown(current, diff=diff)
    assert md.index("## Since the previous report") < md.index("## Table")
    assert "Previous status: DRIFT; 3 new, 2 worse, 7 unchanged, 2 resolved." in md
    section = md[md.index("## Since the previous report") : md.index("## Table")]
    rows = [line for line in section.splitlines() if line.startswith("| ")][2:]
    assert rows[0] == "| new | `income` | psi | ok | drift | PSI 8.281, p<0.001 |"
    assert [r.split("|")[1].strip() for r in rows] == ["new"] * 3 + ["worse"] * 2 + ["resolved"] * 2
    assert "## Since the previous report" not in to_markdown(current)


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


# ---------------------------------------------------------------------- HTML


def test_html_is_self_contained_and_well_nested(drifted_comparison: Comparison) -> None:
    page = to_html(drifted_comparison, title="Nightly customers")
    assert "<title>Nightly customers</title>" in page
    assert_self_contained(page)


def test_html_diff_section(next_batch: tuple[Comparison, ReportDiff]) -> None:
    current, diff = next_batch
    page = to_html(current, diff=diff)
    check_tags(page)
    start, end = page.index("<h2>Since the previous report</h2>"), page.index("<h2>Table</h2>")
    section = page[start:end]
    assert "3 new, 2 worse, 7 unchanged, 2 resolved" in section
    rows = re.findall(r"<tr><td>(\w+)</td><td>(.*?)</td>", section)
    assert [change for change, _ in rows] == ["new"] * 3 + ["worse"] * 2 + ["resolved"] * 2
    # every listed column is still in the report, so every name links to its section
    anchors = dict(re.findall(r'<details class="column" id="([\w-]+)".*?<code>(\w+)</code>', page))
    for _, cell in rows:
        link = re.fullmatch(r'<a href="#([\w-]+)"><code>(\w+)</code></a>', cell)
        assert link is not None, cell
        assert anchors[link[1]] == link[2]
    assert "Since the previous report" not in to_html(current)


def test_html_diff_marks_absent_findings(clean_comparison: Comparison) -> None:
    diff = ReportDiff(
        Status.DRIFT,
        Status.OK,
        [FindingChange("gone", "psi", Status.DRIFT, None, "PSI <0.5>")],
    )
    page = to_html(clean_comparison, diff=diff)
    check_tags(page)
    assert (
        "<tr><td>resolved</td><td><code>gone</code></td><td>psi</td>"
        '<td><span class="pill drift">drift</span></td><td><span class="meta">absent</span></td>'
        "<td>PSI &lt;0.5&gt;</td></tr>"
    ) in page


def test_html_sections_follow_the_column_order(drifted_comparison: Comparison) -> None:
    page = to_html(drifted_comparison)
    sections = re.findall(r'<details class="column" id="(col-\d+)"( open)?>', page)
    assert len(sections) == len(drifted_comparison.columns)
    assert [s[1] == " open" for s in sections] == [True] * len(EXPECTED) + [False] * (
        len(sections) - len(EXPECTED)
    )
    rows = re.findall(r'<tr><td><a href="#(col-\d+)"><code>([^<]*)</code>', page)
    assert [r[0] for r in rows] == [s[0] for s in sections]
    assert set(r[1] for r in rows[: len(EXPECTED)]) == set(EXPECTED)
    assert '<span class="pill drift big">drift</span>' in page


def test_html_charts_every_compared_column(drifted_comparison: Comparison) -> None:
    page = to_html(drifted_comparison)
    compared = [c for c in drifted_comparison.columns if c.bins is not None]
    assert page.count('<svg class="dist"') == len(compared)
    age = drifted_comparison.column("age")
    assert age.bins is not None
    chart = page[page.index('aria-label="Share of rows per bin of age,') :]
    chart = chart[: chart.index("</svg>")]
    assert chart.count('<g class="bin">') == len(age.bins.labels)
    assert "Distribution not compared: datetime column." in page


def test_clean_html_has_every_section_closed(clean_comparison: Comparison) -> None:
    page = to_html(clean_comparison)
    assert " open>" not in page
    assert '<span class="pill ok big">ok</span>' in page
    check_tags(page)


def test_html_escapes_names_values_and_title() -> None:
    name = '<b class="x">&</b>'
    ref = pd.DataFrame({name: ["<i>", "y", "z"] * 200})
    cur = pd.DataFrame({name: ["<i>"] * 300 + ["<script>"] * 300})
    page = to_html(compare(ref, cur), title="a < b")
    assert "<title>a &lt; b</title>" in page
    assert name not in page and "&lt;b class=&quot;x&quot;&gt;&amp;&lt;/b&gt;" in page
    assert "<script" not in page and "&#x27;&lt;script&gt;&#x27;" in page
    check_tags(page)


def test_html_draws_only_the_largest_categories() -> None:
    rng = np.random.default_rng(3)
    cats = [f"c{i:02d}" for i in range(40)]
    p = np.r_[np.full(10, 0.07), np.full(30, 0.01)]
    ref = pd.DataFrame({"cat": rng.choice(cats, 4_000, p=p)})
    cur = pd.DataFrame({"cat": rng.choice(cats, 4_000, p=p)})
    page = to_html(compare(ref, cur))
    assert page.count('<g class="bin">') == MAX_CHART_BINS
    assert f"{40 - MAX_CHART_BINS} more categories not drawn" in page
    assert page.count("<tr><td>&#x27;c") == 40  # the count table lists every bin


def test_large_bin_edges_are_grouped_not_exponential() -> None:
    values = np.linspace(20_000.0, 120_000.0, 1_001)
    labels = _bin_labels(bin_columns(values, values, n_bins=2))
    assert labels == [("\u2264 70,000", "(-inf, 70000]"), ("> 70,000", "(70000, inf)")]
    assert _edge(31_449.0) == "31,450" and _edge(-45_678.9) == "-45,680"
    assert _edge(0.028251) == "0.02825" and _edge(999.5) == "999.5"


def test_numeric_bin_labels_are_right_closed_intervals() -> None:
    bins = bin_columns(np.arange(1.0, 101.0), np.arange(1.0, 101.0), n_bins=4)
    assert _bin_labels(bins) == [
        ("≤ 25", "(-inf, 25]"),
        ("25 – 50", "(25, 50]"),
        ("50 – 75", "(50, 75]"),
        ("> 75", "(75, inf)"),
    ]


def test_html_shows_the_value_range_of_numeric_columns() -> None:
    ref = pd.DataFrame({"income": np.linspace(12_000.0, 360_000.0, 500), "plan": ["a", "b"] * 250})
    cur = ref.copy()
    cur.loc[:49, "income"] /= 1_000
    page = to_html(compare(ref, cur))
    assert "range: reference 12,000 to 360,000, current 12 to 360,000" in page
    assert page.count("range: reference") == 1  # not for the categorical column


def test_html_shows_the_trimmed_bounds() -> None:
    values = np.tile([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0], 10)
    ref = pd.DataFrame({"x": np.r_[values, 1e6, -1e6]})
    page = to_html(compare(ref, ref, thresholds=Thresholds(range_trim=2)))
    expected = "range: reference -1,000,000 to 1,000,000 (bounds 1 to 9 without the 2 most extreme"
    assert expected in page
    assert "(bounds" not in to_html(compare(ref, ref))


@pytest.fixture(scope="module")
def broken_correlation() -> Comparison:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(21)

    def snapshot(rho: float) -> pd.DataFrame:
        x = rng.normal(size=3_000)
        y = rho * x + np.sqrt(1 - rho**2) * rng.normal(size=3_000)
        return pd.DataFrame({"x": x, "y": y, "noise": rng.normal(size=3_000)})

    return compare(snapshot(0.8), snapshot(-0.8), multivariate=True)


def test_markdown_lists_the_multivariate_importances(broken_correlation: Comparison) -> None:
    page = to_markdown(broken_correlation)
    line = next(ln for ln in page.splitlines() if ln.startswith("- multivariate:"))
    assert re.match(r"- multivariate: AUC drop when a column is shuffled: `[xy]` 0\.\d{3}", line)
    assert re.search(r"`noise` -?0\.\d{3}$", line)  # least important, listed last
    assert "- **drift** classifier AUC" in page


def test_html_importance_table_links_to_columns(broken_correlation: Comparison) -> None:
    page = to_html(broken_correlation)
    check_tags(page)
    assert '<details class="bins" open><summary>Multivariate check' in page
    section = page.split("Multivariate check")[1].split("</details>")[0]
    linked = re.findall(r'<a href="#(col-\d+)"><code>(\w+)</code></a>', section)
    assert [name for _, name in linked][2] == "noise"
    for anchor, name in linked:
        assert f'id="{anchor}"' in page
        assert page.split(f'id="{anchor}"')[1].split("</summary>")[0].count(f"<code>{name}</code>")


def test_no_importances_without_the_multivariate_check(drifted_comparison: Comparison) -> None:
    assert "multivariate" not in to_markdown(drifted_comparison)
    assert "Multivariate check" not in to_html(drifted_comparison)


# ------------------------------------------------------------- weighted grading


@pytest.fixture(scope="module")
def weighted_comparison() -> Comparison:
    """Only age moves, and it holds 2% of the weight."""
    rng = np.random.default_rng(6)
    ref = customers(rng, 3_000, 0, "2026-10-01")
    cur = customers(rng, 3_000, 3_000, "2026-11-01")
    cur["age"] += 0.6 * 11
    weights = {"age": 0.02, "income": 0.5, "score": 0.48}
    return compare(ref, cur, weights=weights, default_weight=0.0)


def test_text_always_shows_the_weighted_verdict(weighted_comparison: Comparison) -> None:
    lines = to_text(weighted_comparison).splitlines()
    assert lines[0] == "status: OK"
    assert lines[3].split()[:2] == ["(table)", "ok"]
    assert "2.0% of the column weight drifted" in lines[3]
    assert lines[4].split()[:2] == ["age", "drift"]


def test_markdown_has_a_weight_column_only_when_weighted(
    weighted_comparison: Comparison, clean_comparison: Comparison
) -> None:
    rows = [r for r in to_markdown(weighted_comparison).splitlines() if r.startswith("| ")]
    assert "| Weight |" in rows[0]
    assert {len(r.split(" | ")) for r in rows} == {8}
    cells = {r.split(" | ")[0]: r.split(" | ")[3] for r in rows[1:]}
    assert cells["| `income`"] == "50.0%"
    assert cells["| `plan`"] == "0"
    assert "Weight" not in to_markdown(clean_comparison)


def test_html_weight_column(weighted_comparison: Comparison, clean_comparison: Comparison) -> None:
    page = to_html(weighted_comparison)
    check_tags(page)
    assert '<th class="num">Weight</th>' in page
    assert '<td class="num">48.0%</td>' in page
    assert "Weight</th>" not in to_html(clean_comparison)
