"""Execute every ```python block in README.md and parse every ```json config,
so the documentation cannot rot."""

import json
import re
from pathlib import Path

import pytest

from ds_radar.config import parse_config

README = Path(__file__).resolve().parents[1] / "README.md"
TEXT = README.read_text(encoding="utf-8")
BLOCKS = re.findall(r"```python\n(.*?)```", TEXT, flags=re.S)
CONFIGS = re.findall(r"```json\n(.*?)```", TEXT, flags=re.S)


def test_readme_has_python_examples() -> None:
    assert BLOCKS


@pytest.mark.parametrize("code", BLOCKS, ids=[f"block{i}" for i in range(len(BLOCKS))])
def test_readme_block_runs(code: str, capsys: pytest.CaptureFixture[str]) -> None:
    exec(compile(code, str(README), "exec"), {"__name__": "__readme__"})
    capsys.readouterr()


def test_readme_config_is_valid() -> None:
    assert CONFIGS
    for text in CONFIGS:
        parse_config(json.loads(text))
