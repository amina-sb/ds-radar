"""JSON configuration for the command-line tool.

A config file keeps per-column settings next to the pipeline instead of in a
long command line::

    {
      "thresholds": {"alpha": 0.001, "psi_drift": 0.3},
      "columns": {
        "age": {"psi_warn": 0.2, "psi_drift": 0.5, "weight": 3},
        "zip_code": {"kind": "categorical"},
        "comment": {"ignore": true}
      },
      "keys": ["order_id"],
      "dates": ["created_at"],
      "multivariate": true
    }

``thresholds`` changes the global :class:`~ds_radar.compare.Thresholds`.
Each entry under ``columns`` may set ``kind``, ``ignore``, ``weight`` and any
threshold field, which is applied on top of the global thresholds for that
column only. A ``weight`` on any column, or a top-level ``default_weight``
(the weight of the columns without one, 1 if not given), switches to
weighted grading (``compare(..., weights=...)``).
``multivariate`` turns on the classifier two-sample test (``--multivariate``).
Unknown keys are errors, so a typo cannot silently turn a check off.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from ds_radar.binning import ColumnKind
from ds_radar.compare import Thresholds

__all__ = ["Config", "parse_config", "read_config", "read_weights"]

_TOP_LEVEL = {
    "thresholds",
    "columns",
    "keys",
    "dates",
    "ignore",
    "multivariate",
    "default_weight",
}
_THRESHOLD_FIELDS = {f.name for f in fields(Thresholds)}


@dataclass(frozen=True)
class Config:
    thresholds: Thresholds = field(default_factory=Thresholds)
    overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    kinds: dict[str, ColumnKind] = field(default_factory=dict)
    ignore: list[str] = field(default_factory=list)
    keys: list[str] | None = None
    dates: list[str] = field(default_factory=list)
    multivariate: bool = False
    weights: dict[str, float] | None = None
    default_weight: float = 1.0


def _names(value: object, where: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{where} must be a list of column names")
    return list(value)


def _thresholds(value: object, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be an object")
    unknown = sorted(set(value) - _THRESHOLD_FIELDS)
    if unknown:
        raise ValueError(f"unknown threshold(s) in {where}: {unknown}")
    for k, v in value.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{where}.{k} must be a number")
    return dict(value)


def _weight(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} must be a non-negative number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{where} must be a non-negative number")
    return float(value)


def parse_config(data: object) -> Config:
    """Validate a decoded config document and turn it into a :class:`Config`."""
    if not isinstance(data, dict):
        raise ValueError("config must be a JSON object")
    unknown = sorted(set(data) - _TOP_LEVEL)
    if unknown:
        raise ValueError(f"unknown config key(s): {unknown}")

    thresholds = replace(Thresholds(), **_thresholds(data.get("thresholds", {}), "thresholds"))
    ignore = _names(data.get("ignore", []), "ignore")
    keys = _names(data["keys"], "keys") if "keys" in data else None
    dates = _names(data.get("dates", []), "dates")
    multivariate = data.get("multivariate", False)
    if not isinstance(multivariate, bool):
        raise ValueError("multivariate must be true or false")

    columns = data.get("columns", {})
    if not isinstance(columns, dict):
        raise ValueError("columns must be an object keyed by column name")
    overrides: dict[str, dict[str, Any]] = {}
    kinds: dict[str, ColumnKind] = {}
    weights: dict[str, float] = {}
    for name, entry in columns.items():
        where = f"columns.{name}"
        if not isinstance(entry, dict):
            raise ValueError(f"{where} must be an object")
        entry = dict(entry)
        if "kind" in entry:
            try:
                kinds[name] = ColumnKind(entry.pop("kind"))
            except ValueError:
                raise ValueError(f"{where}.kind must be 'numeric' or 'categorical'") from None
        if "ignore" in entry:
            flag = entry.pop("ignore")
            if not isinstance(flag, bool):
                raise ValueError(f"{where}.ignore must be true or false")
            if flag and name not in ignore:
                ignore.append(name)
        if "weight" in entry:
            weights[name] = _weight(entry.pop("weight"), f"{where}.weight")
        if entry:
            overrides[name] = _thresholds(entry, where)
    weighted = bool(weights) or "default_weight" in data
    default_weight = _weight(data.get("default_weight", 1.0), "default_weight")
    return Config(
        thresholds,
        overrides,
        kinds,
        ignore,
        keys,
        dates,
        multivariate,
        weights if weighted else None,
        default_weight,
    )


def read_config(path: str | Path) -> Config:
    """Read and validate a JSON config file."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: invalid JSON: {e}") from None
    try:
        return parse_config(data)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None


def read_weights(path: str | Path) -> dict[str, float]:
    """Read column weights from a JSON object of column name to weight, such as
    a model's feature importances exported with ``json.dump``."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: invalid JSON: {e}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path}: weights must be a JSON object of column name to weight")
    try:
        return {str(name): _weight(w, f"weight of {name!r}") for name, w in data.items()}
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
