# Roadmap

`ds-radar` compares a reference snapshot of a table with a current one and
answers: *did anything change that should stop this pipeline?*

Status legend: `[x]` done, `[ ]` planned.

**Released:** 0.1.0 completes the MVP (stages 1-4); 0.2.0 adds the range check
and the comparison with the previous run's report; 0.3.0 adds integer key
detection and the multivariate check; 0.4.0 adds the comparison by period;
0.5.0 compares periods with the previous period or the previous season; 0.6.0
stores bin counts and re-draws stored reports, single and by period.

**Next up:** profile a comparison of large tables (10-50 million rows) to
decide between sampling with a confidence interval and a compiled binning pass
(Ideas). The release tags cannot be pushed from the scheduled runs (the push
is refused), so v0.1.0 to v0.6.0 still need to be tagged by hand.

## Stage 1 - Drift metrics (done)

- [x] Shared binning: reference-quantile bins for numeric columns, frequency
      tables for categorical columns (with unseen categories)
- [x] Population stability index (PSI)
- [x] Two-sample Kolmogorov-Smirnov test
- [x] Chi-square test of homogeneity with sparse-category pooling
- [x] Jensen-Shannon distance

## Stage 2 - Schema and quality (done)

- [x] Schema diff: added / removed columns, dtype changes
- [x] Missing-value rate change per column
- [x] Cardinality change and new / vanished categories
- [x] Constant-column and duplicate-row checks

## Stage 3 - Column profile and comparison (done)

- [x] `compare(reference, current)` producing one result per column with the
      metric chosen by column kind, plus graded status (ok / warn / drift)
- [x] Configurable thresholds and per-column overrides
- [x] End-to-end tests on generated snapshots with known, injected drift

## Stage 4 - Report and CLI (done)

- [x] Text, Markdown and JSON reports
- [x] Self-contained HTML report
- [x] `ds-radar` command for CSV / Parquet snapshots
- [x] CI-gate mode: exit code from the worst status, with `--fail-on`
- [x] JSON config file for thresholds and per-column settings
- [x] Bundled example data and a README quickstart that runs as a test
- [x] Release 0.1.0

## After 0.1.0

- [x] Out-of-range check for numeric columns: share of current values outside
      the reference's minimum and maximum, with an exact rank test, graded like
      the new-category share (catches unit errors PSI and KS miss)
- [x] Compare a new JSON report with the previous run's: `diff_reports` labels
      findings new / worse / unchanged / better / resolved
- [x] CLI: `--previous report.json`, a "since the previous report" section in the
      text, Markdown and HTML reports, and `--fail-on-new` to gate on regressions only
- [x] Release 0.2.0 (range check, previous-run comparison)

## After 0.2.0

- [x] Skip integer key columns (distinct integers, sorted or dense) in the
      distribution checks, like string identifiers
- [x] Multivariate drift: classifier two-sample test with an exact held-out
      Mann-Whitney p-value and per-column permutation importance
      (`domain_classifier_test`, docs/design.md section 10)
- [x] Run it from `compare` as a graded table finding (opt-in), AUC levels
      measured against the PSI levels (docs/design.md section 10), and show
      it in the text, Markdown, JSON and HTML reports
- [x] `--multivariate` on the command line and in the config file
- [x] Release 0.3.0 (integer keys, multivariate check)

## After 0.3.0

- [x] Compare a current table period by period against the reference
      (`compare_periods`): onset of each problem, gaps and short periods
      listed, text / Markdown / JSON reports, `--by-period` on the command line
- [x] HTML report by period: a column-by-period status grid linked to each
      period's flagged findings (`periods_to_html`, `-o report.html`)
- [x] Release 0.4.0 (comparison by period)

## After 0.4.0

- [ ] Push the release tags (v0.1.0 to v0.6.0) and create their GitHub
      releases; the CHANGELOG compare links point to them
- [x] Compare each period with the previous one instead of a fixed reference
      (`compare_periods(..., against="previous")`, `--against previous`), for
      trending or seasonal data where only sudden changes matter; about 1.6
      times the false alarms per period when periods are small
      (docs/design.md section 12)
- [x] Compare each period with the same period one season earlier
      (`against="season"`, `--against season --season 7`), for data with a
      weekly pattern sliced by day; measured on patterned and pattern-free
      data (docs/design.md section 12)
- [x] Release 0.5.0 (comparison with the previous period and season)

## After 0.5.0

- [x] Optional bin counts in the JSON report (`bins=True`, `--bin-counts`)
      and `bins_from_dict` to read them back; PSI and chi-square recompute
      exactly from the stored counts (docs/design.md section 11)
- [x] Re-draw a stored JSON report (`comparison_from_dict`,
      `--from-report`): identical text, Markdown and HTML with stored bin
      counts (docs/design.md section 11)
- [x] Read reports by period back as well (`periods_from_dict`,
      `--from-report weekly.json`): the same text, Markdown and HTML grid,
      period bounds rebuilt from the start and frequency (docs/design.md
      section 11)
- [x] Release 0.6.0 (stored bin counts, re-drawn reports)

## Ideas

- Weight columns by importance instead of worst-of grading
- Drift on a sample with a confidence interval for very large tables
- Rust or Go core for the binning pass, only if profiling shows it matters
