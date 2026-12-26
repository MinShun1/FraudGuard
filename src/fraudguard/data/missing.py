"""Missing-value codes used by the BAF dataset.

The datasheet encodes missing values as sentinels instead of empty cells: ``-1`` in five
columns, and any negative value in ``intended_balcon_amount``. These helpers make the codes
explicit. They are pure functions; callers decide where to apply them (the model pipeline in
Phase 2). Stored data always keeps the original values.
"""

from __future__ import annotations

import pandas as pd

from fraudguard.config import FeatureSpecs

INDICATOR_SUFFIX = "__missing"


def missing_mask(frame: pd.DataFrame, specs: FeatureSpecs) -> pd.DataFrame:
    """Boolean frame marking coded-missing values, one column per column with a rule."""
    masks: dict[str, pd.Series] = {}
    for spec in specs.columns:
        if spec.missing is None or spec.name not in frame.columns:
            continue
        values = frame[spec.name]
        if spec.missing.equals is not None:
            masks[spec.name] = values == spec.missing.equals
        else:
            masks[spec.name] = values < spec.missing.below
    return pd.DataFrame(masks, index=frame.index)


def apply_missing_codes(
    frame: pd.DataFrame, specs: FeatureSpecs, *, add_indicators: bool = False
) -> pd.DataFrame:
    """Return a copy with coded-missing values replaced by NaN.

    Affected columns become ``float64``. With ``add_indicators=True`` an ``int8`` column
    ``<name>__missing`` is added for each affected column. The input is not modified.
    """
    result = frame.copy()
    mask = missing_mask(frame, specs)
    for column in mask.columns:
        is_missing = mask[column]
        if add_indicators:
            result[f"{column}{INDICATOR_SUFFIX}"] = is_missing.astype("int8")
        result[column] = result[column].astype("float64").mask(is_missing)
    return result


def missing_rates(frame: pd.DataFrame, specs: FeatureSpecs) -> pd.Series:
    """Share of coded-missing values per column (0.0 to 1.0)."""
    return missing_mask(frame, specs).mean()


def invalid_codes(frame: pd.DataFrame, specs: FeatureSpecs) -> dict[str, int]:
    """Negative values that are not the documented code, per column with an ``equals`` rule.

    For example -2 in a column whose missing code is -1. Such values are left unchanged by
    :func:`apply_missing_codes` and reported here as invalid. Columns whose rule covers every
    negative value (``below: 0``) cannot hold an invalid code.
    """
    counts: dict[str, int] = {}
    for spec in specs.columns:
        if spec.missing is None or spec.missing.equals is None or spec.name not in frame.columns:
            continue
        values = frame[spec.name]
        counts[spec.name] = int(((values < 0) & (values != spec.missing.equals)).sum())
    return counts
