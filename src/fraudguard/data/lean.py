"""Lean in-memory data types, used by every modelling job (protocol amendment A1).

Every Phase 2 job holds its data as float32 numbers and pandas categoricals. This is part of the
pre-registered setup, applied identically to every candidate, and not a memory fallback.
"""

from __future__ import annotations

import pandas as pd

from fraudguard.config import FeatureSpecs
from fraudguard.data.missing import missing_mask

INTEGER_KINDS: frozenset[str] = frozenset({"target", "time", "binary"})


def to_lean_dtypes(
    frame: pd.DataFrame, specs: FeatureSpecs, *, map_missing: bool = False
) -> pd.DataFrame:
    """Return a lean copy of ``frame``; the input is not modified.

    - target, time and binary columns become ``int8`` (exact);
    - integer and float columns become ``float32``;
    - categorical columns become pandas categoricals with the configured category list, so the
      category codes are identical in every fold; a value outside the list becomes missing.

    With ``map_missing=True`` the dataset's missing-value codes become NaN, using the
    per-feature rules of ``configs/features.yaml`` (no blanket "negative means missing" rule).
    Columns not described in ``specs`` are kept unchanged.
    """
    mask = missing_mask(frame, specs) if map_missing else None
    columns: dict[str, pd.Series] = {}
    for name in frame.columns:
        values = frame[name]
        try:
            spec = specs.get(name)
        except KeyError:
            columns[name] = values.copy()
            continue
        if spec.kind in INTEGER_KINDS:
            columns[name] = values.astype("int8")
        elif spec.kind == "categorical":
            dtype = pd.CategoricalDtype(categories=list(spec.categories or ()))
            columns[name] = values.astype("object").astype(dtype)
        else:
            converted = values.astype("float32")
            if mask is not None and name in mask.columns:
                converted = converted.mask(mask[name].to_numpy())
            columns[name] = converted
    return pd.DataFrame(columns, index=frame.index)
