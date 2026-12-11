"""Schema differences between two snapshots of a table."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from ds_radar.binning import infer_kind


@dataclass(frozen=True)
class DtypeChange:
    """A column whose dtype differs between the snapshots.

    ``kind_changed`` is True when the column also moved between numeric and
    categorical. ``int64 -> float64`` (an integer column that gained missing
    values) is a dtype change only; ``int64 -> object`` is both, and means the
    column can no longer be compared with numeric drift metrics.
    """

    column: str
    reference: str
    current: str
    kind_changed: bool


@dataclass(frozen=True)
class SchemaDiff:
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    dtype_changes: list[DtypeChange] = field(default_factory=list)
    common: list[str] = field(default_factory=list)

    @property
    def unchanged(self) -> bool:
        return not (self.added or self.removed or self.dtype_changes)


def schema_diff(reference: pd.DataFrame, current: pd.DataFrame) -> SchemaDiff:
    """Columns added, removed and changed in type between two frames.

    Columns are matched by name; order is ignored. ``common`` lists the columns
    present in both, in reference order, and is what drift is computed on.
    Column names are compared as strings, as they would be after a round trip
    through CSV.
    """
    reference = reference.rename(columns=str)
    current = current.rename(columns=str)
    for name, df in (("reference", reference), ("current", current)):
        dupes = df.columns[df.columns.duplicated()].tolist()
        if dupes:
            raise ValueError(f"{name} has duplicate column names: {dupes}")
    ref_cols = list(reference.columns)
    cur_cols = list(current.columns)
    ref_set, cur_set = set(ref_cols), set(cur_cols)
    common = [c for c in ref_cols if c in cur_set]
    changes = [
        DtypeChange(
            c,
            str(reference[c].dtype),
            str(current[c].dtype),
            kind_changed=infer_kind(reference[c]) is not infer_kind(current[c]),
        )
        for c in common
        if reference[c].dtype != current[c].dtype
    ]
    return SchemaDiff(
        added=[c for c in cur_cols if c not in ref_set],
        removed=[c for c in ref_cols if c not in cur_set],
        dtype_changes=changes,
        common=common,
    )
