# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `range_trim` in `Thresholds` (and in the config file, globally or per
  column): the range check takes its bounds from the `(k + 1)`-th smallest
  and largest reference values, so `k` stray extremes in the reference no
  longer mask everything up to them. The p-value stays exact, a
  hypergeometric tail that equals the old closed form at `k = 0`
  (docs/design.md, section 8). `range_change(..., trim=k)` and
  `outside_range_p_value(..., trim=k)` take it directly.
- `RangeChange.trim`, `.lower` and `.upper`, and `trim`, `lower` and `upper`
  in each JSON range entry; reports without them read back with no trim.
- The README's config example is checked by the test suite.

### Changed

- JSON reports list `range_trim` with the other thresholds.

## [0.9.0] - 2026-12-31

Less time and memory on large snapshots.

### Added

- `readers.snapshot_columns` reads the column names of a CSV header or a
  Parquet schema without reading rows, and `read_snapshot(skip=...)` leaves
  the named columns unread.
- `compare(header=...)`: the column names of both snapshot files, for frames
  read without their ignored columns. Names in `ignore`, `keys`,
  `overrides`, `kinds` and `weights` are checked against it, and a header
  column in neither frame must be ignored.
- `benchmarks/ignored_columns.py`: time and peak memory of a comparison with
  an ignored free-text column, read and unread.

### Changed

- The command-line tool leaves ignored columns unread. With a 160-character
  text column ignored, peak memory at 1 million rows per snapshot falls from
  1.12 to 0.79 GB (CSV) and from 1.30 to 0.74 GB (Parquet), and Parquet
  comparisons run 1.5x faster; reports are unchanged (docs/design.md,
  section 13).

- `ks_test` computes the statistic from one merge of the two sorted samples
  above 10,000 values per sample instead of calling `ks_2samp`, with the same
  asymptotic p-value; values can differ from SciPy's in the last digit (#10).
- `compare` sorts a numeric column once for the constant check and the drift
  checks (new `quality.sorted_values` and `constant_change_from_sorted`).
  Together 1.3-1.4x faster on `benchmarks/large_tables.py`
  (docs/design.md, section 13).

## [0.8.0] - 2026-12-30

Grading by column weight, for tables whose columns do not matter alike.

### Added

- Weighted grading: `compare(..., weights=..., default_weight=...)` grades
  the share of the total column weight on drifted and on flagged columns as
  a `weighted_drift` table finding (`weighted_warn` / `weighted_drift` in
  `Thresholds`, 0.1 / 0.25), and the overall status becomes the worst table
  finding, so a column gates only through its weight (#9).
- `Comparison.weighted`, `Comparison.weighted_share()` and
  `ColumnReport.weight`; the JSON report records `grading` and each column's
  `weight`, and `comparison_from_dict` reads them back.
- `benchmarks/weighted_grading.py`: gate decisions of worst-of, importance
  and equal weights on a 20-feature table (docs/design.md, section 9).
- Weights in the config file (`weight` per column, top-level
  `default_weight`) and on the command line (`--weights FILE` with a JSON
  object of column weights, `--default-weight`).
- A Weight column (each column's share of the total) in the Markdown and
  HTML reports of a weighted comparison; the text report always lists the
  `weighted_drift` finding.
- `FindingChange.table` and `ReportDiff.weighted`.

### Changed

- With a weighted current report, `ReportDiff.regression_status()` and so
  `--fail-on-new` count only table findings, like the report's own status: a
  new drift on a column without weight is listed but no longer fails the
  gate.

## [0.7.0] - 2026-12-29

`compare` on large tables, 3-4 times faster, and a fix for columns with a
`category` dtype.

### Added

- `benchmarks/large_tables.py`: times `compare` on an event-like table of a
  few million rows and profiles it with `--profile` (docs/design.md,
  section 13).
- `duplicate_change(..., unique_reference=..., unique_current=...)`: columns
  known to be unique in a snapshot, which then has no duplicate rows and is
  not hashed.
- `value_counts` in `ds_radar.binning`, and `bin_categorical_from_counts`,
  `cardinality_change_from_counts` and `constant_change_from_counts`, which
  take those counts instead of hashing the column again.

### Changed

- `compare` is 3.1-3.6 times faster on tables of 1-5 million rows: each
  categorical column is hashed once per snapshot, each numeric column sorted
  once for the bins, KS test and range check, and the duplicate check skips
  the row hash when a column is unique. 10 million rows take 28 s.
- The constant check finds the top value of a numeric column by sorting
  instead of hashing; when several values tie, the smallest is reported
  rather than the first to appear.

### Fixed

- Columns with a pandas `category` dtype were counted by their declared
  categories: a column that collapsed to one observed value was not flagged
  as constant, vanished categories were not listed and unused categories got
  empty bins. Distinct values, the top value, new / vanished categories and
  categorical bins now count observed values only (#8).

## [0.6.0] - 2026-12-28

Stored reports: bin counts in the JSON report, and any stored report, single
or by period, rendered again without the snapshots.

### Added

- `to_dict` / `to_json` / `periods_to_dict` / `periods_to_json` take
  `bins=True` to store each compared column's bin edges or categories with
  the reference and current counts under `bins` (`null` otherwise; added
  within schema version 1), and `ds_radar.report.bins_from_dict` reads them
  back, so a stored report can be re-drawn or its PSI and chi-square checked
  without the snapshots (#6).
- `--bin-counts` on the command line for the JSON format.
- `ds_radar.report.comparison_from_dict` reads a JSON report back into a
  `Comparison`; with stored bin counts it renders the same text, Markdown
  and HTML as the original.
- `--from-report FILE` renders a stored report again instead of comparing
  snapshots, with `--previous` and `--fail-on` as usual.
- `CardinalityChange.n_new` / `n_vanished`: the full counts, also when the
  category lists are truncated (a report read back).
- `ds_radar.report.periods_from_dict` reads a JSON report by period back
  into a `PeriodComparison`, and `--from-report` accepts one: the text,
  Markdown, HTML grid and exit status match the original run's (#7).
- `read_report(path, periods=True)` also loads a report by period.

### Changed

- `--previous` together with `--from-report` of a report by period is an
  error, as it is with `--by-period`.

## [0.5.0] - 2026-12-26

Comparisons by period against the previous period and the previous season.

### Added

- `compare_periods(..., against="previous")` compares each period with the
  previous compared period (the first with the reference), so a slow trend or
  a seasonal mix is not flagged and a sudden change shows in the period where
  it happens. `Period.baseline` names the period used and
  `PeriodComparison.n_reference` the reference's row count (#5).
- `--against reference|previous` on the command line with `--by-period`.
- Reports by period say what each period was compared with: the rows line,
  an Against column in the Markdown period table, the baseline in each HTML
  period section, and `against`, `n_reference` and a per-period `baseline` in
  the JSON report (added within schema version 1).
- False-alarm rates against the previous period in
  `benchmarks/period_false_alarms.py` and docs/design.md, section 12.
- `compare_periods(..., against="season", season=7)` compares each period
  with the latest compared period a whole number of seasons earlier (a day
  with the same weekday a week before), and the first season with the
  reference. A weekly pattern sliced by day is not flagged: 1.8% of days in
  weeks 2-4 against 29.6% for the reference and 30.0% for the previous day
  (`benchmarks/period_weekly_pattern.py`); a lasting change is flagged for one
  season. `PeriodComparison.season` records the length.
- `--against season --season N` on the command line; the reports name the
  season, and the JSON report has a `season` key (null for the other modes,
  added within schema version 1).

### Fixed

- `ks_test` no longer passes on SciPy's "Exact calculation unsuccessful"
  warning for near-identical samples of equal size, common when periods are
  compared with each other; the asymptotic p-value SciPy falls back to is
  kept.

## [0.4.0] - 2026-12-25

Comparison of a current table period by period.

### Added

- `ds_radar.compare_periods`: slice the current table by a timestamp column
  into calendar periods (`freq`, a pandas period alias) and compare each
  period with the reference. Gaps and periods below `min_rows` are listed but
  not compared; rows without a timestamp are counted. `PeriodComparison`
  gives each column's status per period (`column_statuses()`), the
  column-by-period tables `statuses()` and `values(check)`, `onset()` (the
  first period from which a column stays flagged up to the latest one) and
  `flagged()`.
- Reports by period: `render_periods.periods_to_text` (one character per
  period for each flagged column), `periods_to_markdown` (column and period
  tables), `periods_to_html` (a column-by-period status grid whose cells link
  to each period's findings) and `report.periods_to_json` (`"mode":
  "periods"`, every period's full comparison in the single-report layout).
- `--by-period COL`, `--freq` and `--min-rows` on the command line, with any
  of the four report formats; the time column is parsed as timestamps in the
  current file only.
- `benchmarks/period_false_alarms.py`: how often an unchanged table gets a
  flagged period, by number and size of periods.

## [0.3.0] - 2026-12-21

Multivariate drift check and integer key detection.

### Added

- `ds_radar.domain_classifier_test`: classifier two-sample test for
  multivariate drift. Gradient boosting is trained on half of the rows to tell
  the snapshots apart; the held-out ROC AUC comes with an exact Mann-Whitney
  p-value and a permutation importance per column. Needs scikit-learn (the new
  `multivariate` extra). `kinds` sets how columns are encoded.
- `compare(..., multivariate=True)` runs it on the compared columns as the
  table finding `multivariate`, graded on the held-out AUC
  (`Thresholds.auc_warn` / `auc_drift`, 0.55 / 0.60) and gated by its p-value;
  a flagged finding names the columns that separate the snapshots most.
  `Comparison.multivariate` holds the result.
- `--multivariate` on the command line and `"multivariate": true` in the config
  file. Without scikit-learn the command exits 2 with the install hint.
- The JSON report has a top-level `multivariate` object (AUC, p-value, columns,
  importances); the Markdown and HTML reports list the importances.
- `benchmarks/multivariate_power.py`: size and power of that test on a
  correlation change; `benchmarks/multivariate_thresholds.py`: the AUC it
  reaches on changes of known size, behind the default AUC levels
  (docs/design.md, section 10).

### Changed

- Integer key columns are skipped in the distribution checks like string
  identifiers: at least 50 distinct integers that are sorted in row order or
  fill at least 90% of their range (an auto-increment key, also when read as
  float from a CSV with blanks). They still get the missing-value and constant
  checks; `kinds` turns the detection off for a column.

## [0.2.0] - 2026-12-16

Out-of-range check for numeric columns and comparison with the previous run's report.

### Added

- `ds_radar.quality.range_change`: share of current values below the reference
  minimum or above its maximum, with an exact distribution-free p-value
  (`outside_range_p_value`).
- `compare` grades it for numeric columns as the `out_of_range` check
  (`Thresholds.out_of_range_warn` / `out_of_range_drift`, 1% / 5%);
  `ColumnReport.value_range` holds the result.
- The JSON report has a `range` object per column, and the HTML report shows
  both snapshots' minimum and maximum for numeric columns.
- `ds_radar.diff_reports(previous, current)`: classifies every finding of two JSON
  reports as new, worse, unchanged, better or resolved; `ReportDiff.regression_status()`
  is the worst status among new and worsened findings. `read_report` loads and checks
  a stored report.
- Table findings name their column (`Finding.column`, `column` in the JSON
  `table_findings` entries; `null` for duplicates).
- `ds-radar --previous FILE`: the text, Markdown and HTML reports start with the
  findings that are new, worse, better or resolved since a previous JSON report
  (`to_text`, `to_markdown` and `to_html` take `diff=`). A missing file is
  treated as a first run.
- `--fail-on-new` applies `--fail-on` to new and worsened findings only.

## [0.1.0] - 2026-12-12

First release: the MVP (stages 1-4 of the roadmap).

### Added

- Project skeleton: `src/` layout, `pyproject.toml`, MIT license, GitHub Actions CI with
  tests on Python 3.10-3.13, `ruff` lint and format checks and strict `mypy`.
- `ds_radar.binning`: reference-quantile bins for numeric columns (inverted-CDF
  quantiles, ties collapsed), one bin per category for categorical columns, and
  column-kind inference.
- `ds_radar.metrics`: population stability index, Jensen-Shannon distance,
  two-sample Kolmogorov-Smirnov test and chi-square homogeneity test with
  sparse-bin pooling and Cramer's V.
- `ds_radar.schema.schema_diff`: added, removed and retyped columns, flagging
  dtype changes that move a column between numeric and categorical.
- `ds_radar.quality`: missing-value rate change with a Fisher exact test, and
  cardinality change with new / vanished categories and the share of current rows
  in unseen categories.
- `ds_radar.quality.constant_change`: flags columns that collapsed to a single
  value and reports the most frequent value's share in each snapshot.
- `ds_radar.quality.duplicate_change`: duplicate-row rate over the shared
  columns or a key subset, with a Fisher exact test of the change.
- `CardinalityChange.p_value`: Fisher exact test of the unseen-category share.
- `ds_radar.compare`: runs every check on two frames and grades each finding
  ok / warn / drift, gating effect-size thresholds on significance. Skips
  distribution checks for datetime and identifier-like columns. Supports
  global `Thresholds`, per-column overrides, forced column kinds, ignored
  columns and key columns for duplicates.
- `ds_radar.report.to_dict` / `to_json`: versioned, NaN-free JSON form of a
  comparison with capped category lists.
- `ds_radar.render.to_text` / `to_markdown`: terminal summary and Markdown
  report, worst columns first.
- `ds_radar.render.to_html`: self-contained HTML report (inline CSS, no
  scripts) with a reference-vs-current chart and count table of the bins of
  every compared column.
- `ColumnReport.bins`: the counts PSI and the chi-square test were computed
  from; `compare` now bins each column once instead of once per metric.
- `ds_radar.readers`: CSV/TSV (plain or compressed) and Parquet snapshots,
  date parsing for named columns, and alignment of `int64` / `float64` types
  that only differ because of CSV inference.
- `ds-radar` command with text, Markdown, HTML and JSON output, column options and a
  CI-gate exit status (`--fail-on warn|drift|never`; 2 on bad input).
- `--config`: JSON file with global thresholds and per-column kind, ignore and
  threshold overrides.
- `parquet` optional dependency (`pyarrow`).
- `examples/`: generator, data and config for a synthetic loan-applications
  table with four injected upstream changes, used by the README quickstart,
  an end-to-end test and a CI smoke test.
- `docs/design.md` covering binning, the four drift metrics, schema diff, the
  quality checks, grading, the report formats and the command line.

### Fixed

- Parse errors in a snapshot file now name the file.

[Unreleased]: https://github.com/amina-sb/ds-radar/compare/v0.9.0...HEAD
[0.9.0]: https://github.com/amina-sb/ds-radar/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/amina-sb/ds-radar/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/amina-sb/ds-radar/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/amina-sb/ds-radar/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/amina-sb/ds-radar/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/amina-sb/ds-radar/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/amina-sb/ds-radar/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/amina-sb/ds-radar/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/amina-sb/ds-radar/releases/tag/v0.1.0
