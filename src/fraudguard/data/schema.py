"""Dataset validation built from ``configs/features.yaml``.

Two levels of checks:

* Hard checks stop the pipeline: missing, unexpected or duplicated columns, wrong data types,
  empty cells, unknown categories and invalid values in binary, target and time columns.
* Soft checks only report: values outside the datasheet's documented ranges. They cannot be
  hard checks because the published data itself exceeds some documented ranges.

Soft-check results are counts only. Observed extremes are reported by the development-month
profile instead, so validating the whole file exposes no statistics of the test months.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

try:  # pandera >= 0.24 exposes the pandas API under pandera.pandas
    import pandera.pandas as pa
except ImportError:  # pragma: no cover - older pandera releases
    import pandera as pa
from pandera.errors import SchemaErrors

from fraudguard.config import NUMERIC_KINDS, ColumnSpec, FeatureSpecs

_MAX_EXAMPLES = 5


class DataValidationError(ValueError):
    """The dataset failed one or more hard checks."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = list(errors)
        bullet_list = "\n".join(f"  - {error}" for error in self.errors)
        super().__init__(f"Data validation failed:\n{bullet_list}")


@dataclass(frozen=True)
class RangeFlag:
    """Values outside a column's documented range (a soft check)."""

    column: str
    documented_min: float
    documented_max: float
    n_below: int
    n_above: int


@dataclass
class ValidationResult:
    """Outcome of :func:`validate_frame`."""

    n_rows: int
    n_columns: int
    hard_errors: list[str] = field(default_factory=list)
    range_flags: list[RangeFlag] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.hard_errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "passed": self.passed,
            "hard_errors": list(self.hard_errors),
            "range_flags": [asdict(flag) for flag in self.range_flags],
        }


def _pandas_dtype(spec: ColumnSpec) -> Any:
    if spec.kind == "float":
        return "float64"
    if spec.kind == "categorical":
        return str
    return "int64"  # target, time, binary and integer columns


def _value_checks(spec: ColumnSpec) -> list[pa.Check]:
    if spec.kind in ("target", "binary"):
        return [pa.Check.isin([0, 1])]
    if spec.kind == "time" and spec.range is not None:
        low, high = int(spec.range[0]), int(spec.range[1])
        return [pa.Check.isin(list(range(low, high + 1)))]
    if spec.kind == "categorical" and spec.categories:
        return [pa.Check.isin(list(spec.categories))]
    return []


def build_schema(specs: FeatureSpecs) -> pa.DataFrameSchema:
    """Pandera schema with the hard checks for every column."""
    columns = {
        spec.name: pa.Column(
            dtype=_pandas_dtype(spec),
            checks=_value_checks(spec),
            nullable=False,
            name=spec.name,
        )
        for spec in specs.columns
    }
    return pa.DataFrameSchema(columns=columns, strict=True, coerce=False, name="baf_base")


def check_structure(frame: pd.DataFrame, specs: FeatureSpecs) -> list[str]:
    """Clear messages for missing, unexpected or duplicated column names."""
    errors: list[str] = []
    expected = specs.names
    duplicated = sorted(set(frame.columns[frame.columns.duplicated()]))
    if duplicated:
        errors.append(f"duplicated columns: {duplicated}")
    missing = [name for name in expected if name not in frame.columns]
    if missing:
        errors.append(f"missing columns: {missing}")
    unexpected = [name for name in frame.columns if name not in expected]
    if unexpected:
        errors.append(f"unexpected columns: {unexpected}")
    return errors


def _summarise_schema_errors(exc: SchemaErrors) -> list[str]:
    cases = exc.failure_cases
    messages: list[str] = []
    for (column, check), group in cases.groupby(["column", "check"], dropna=False, sort=True):
        examples = sorted({str(value) for value in group["failure_case"].head(100)})
        shown = ", ".join(examples[:_MAX_EXAMPLES])
        messages.append(f"{column}: failed {check} for {len(group)} value(s) (e.g. {shown})")
    return messages


def range_flags(frame: pd.DataFrame, specs: FeatureSpecs) -> list[RangeFlag]:
    """Count values outside each numeric column's documented range."""
    flags: list[RangeFlag] = []
    for spec in specs.columns:
        if spec.kind not in NUMERIC_KINDS or spec.range is None or spec.name not in frame:
            continue
        low, high = spec.range
        values = frame[spec.name]
        n_below = int((values < low).sum())
        n_above = int((values > high).sum())
        if n_below or n_above:
            flags.append(RangeFlag(spec.name, float(low), float(high), n_below, n_above))
    return flags


def validate_frame(frame: pd.DataFrame, specs: FeatureSpecs) -> ValidationResult:
    """Run the hard checks, then the soft range checks if the hard checks pass."""
    result = ValidationResult(n_rows=len(frame), n_columns=frame.shape[1])
    if frame.empty:
        result.hard_errors.append("the dataset has no rows")
        return result
    result.hard_errors.extend(check_structure(frame, specs))
    if result.hard_errors:
        return result
    try:
        build_schema(specs).validate(frame, lazy=True)
    except SchemaErrors as exc:
        result.hard_errors.extend(_summarise_schema_errors(exc))
        return result
    result.range_flags = range_flags(frame, specs)
    return result
