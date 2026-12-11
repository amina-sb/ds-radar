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
- `docs/design.md` covering binning and the four drift metrics.
