# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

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
- `docs/design.md` covering binning, the four drift metrics, schema diff and the
  quality checks.
