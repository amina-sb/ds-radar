"""Compare two snapshots of a dataset and report drift and data-quality changes."""

from ds_radar.binning import BinnedCounts, ColumnKind, bin_columns, infer_kind
from ds_radar.compare import ColumnReport, Comparison, Finding, Status, Thresholds, compare
from ds_radar.history import Change, FindingChange, ReportDiff, diff_reports, read_report
from ds_radar.metrics import (
    DriftResult,
    chi_square_test,
    js_distance,
    ks_test,
    psi,
)
from ds_radar.multivariate import DomainClassifierResult, domain_classifier_test
from ds_radar.periods import Period, PeriodComparison, compare_periods

__version__ = "0.4.0"

__all__ = [
    "BinnedCounts",
    "Change",
    "ColumnKind",
    "ColumnReport",
    "Comparison",
    "DomainClassifierResult",
    "DriftResult",
    "Finding",
    "FindingChange",
    "Period",
    "PeriodComparison",
    "ReportDiff",
    "Status",
    "Thresholds",
    "bin_columns",
    "chi_square_test",
    "compare",
    "compare_periods",
    "diff_reports",
    "domain_classifier_test",
    "infer_kind",
    "js_distance",
    "ks_test",
    "psi",
    "read_report",
]
