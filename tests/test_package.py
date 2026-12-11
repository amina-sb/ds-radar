import re

import ds_radar


def test_version_is_semver() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", ds_radar.__version__)
