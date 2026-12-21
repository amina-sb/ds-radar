import json
from pathlib import Path

import pytest

from ds_radar.binning import ColumnKind
from ds_radar.config import Config, parse_config, read_config


def test_empty_config_is_the_default() -> None:
    assert parse_config({}) == Config()


def test_full_config() -> None:
    cfg = parse_config(
        {
            "thresholds": {"alpha": 0.001, "psi_drift": 0.3},
            "columns": {
                "age": {"psi_warn": 0.2, "psi_drift": 0.5},
                "zip": {"kind": "categorical"},
                "note": {"ignore": True},
                "code": {"kind": "numeric", "ks_warn": 0.3},
            },
            "keys": ["order_id"],
            "dates": ["created_at"],
            "ignore": ["debug"],
            "multivariate": True,
        }
    )
    assert cfg.thresholds.alpha == 0.001
    assert cfg.thresholds.psi_drift == 0.3
    assert cfg.thresholds.psi_warn == 0.1
    assert cfg.overrides == {"age": {"psi_warn": 0.2, "psi_drift": 0.5}, "code": {"ks_warn": 0.3}}
    assert cfg.kinds == {"zip": ColumnKind.CATEGORICAL, "code": ColumnKind.NUMERIC}
    assert cfg.ignore == ["debug", "note"]
    assert cfg.keys == ["order_id"]
    assert cfg.dates == ["created_at"]
    assert cfg.multivariate


def test_ignore_false_is_allowed() -> None:
    assert parse_config({"columns": {"x": {"ignore": False}}}).ignore == []


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ([], "must be a JSON object"),
        ({"threshold": {}}, "unknown config key"),
        ({"thresholds": {"psi_warning": 0.2}}, "unknown threshold"),
        ({"thresholds": {"alpha": "0.01"}}, "must be a number"),
        ({"thresholds": {"alpha": True}}, "must be a number"),
        ({"thresholds": {"psi_warn": 0.5, "psi_drift": 0.2}}, "psi_warn <= psi_drift"),
        ({"columns": []}, "keyed by column name"),
        ({"columns": {"x": 0.2}}, "columns.x must be an object"),
        ({"columns": {"x": {"kind": "text"}}}, "'numeric' or 'categorical'"),
        ({"columns": {"x": {"ignore": "yes"}}}, "true or false"),
        ({"columns": {"x": {"psi": 0.2}}}, "unknown threshold(s) in columns.x"),
        ({"keys": "id"}, "keys must be a list"),
        ({"dates": [1]}, "dates must be a list"),
        ({"multivariate": "yes"}, "multivariate must be true or false"),
    ],
)
def test_invalid_configs(data: object, message: str) -> None:
    with pytest.raises(ValueError) as e:
        parse_config(data)
    assert message in str(e.value)


def test_read_config_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "radar.json"
    path.write_text('{"thresholds": {"alpha": 0.05}}', encoding="utf-8")
    assert read_config(path).thresholds.alpha == 0.05
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="radar.json: invalid JSON"):
        read_config(path)
    path.write_text(json.dumps({"colums": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="radar.json: unknown config key"):
        read_config(path)
