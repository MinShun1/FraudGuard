"""Synthetic, schema-conformant applications for tests.

Values are drawn at random within the datasheet's documented ranges; nothing is derived
from the real dataset, so these fixtures can be committed and used in CI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraudguard.config import FeatureSpecs


def make_applications(
    specs: FeatureSpecs,
    n_rows: int = 2_000,
    *,
    seed: int = 7,
    fraud_rate: float = 0.05,
    months: tuple[int, ...] = tuple(range(8)),
    missing_rate: float = 0.1,
) -> pd.DataFrame:
    """Random applications that pass every hard check of the schema."""
    rng = np.random.default_rng(seed)
    columns: dict[str, np.ndarray] = {}
    for spec in specs.columns:
        if spec.kind == "target":
            values = (rng.random(n_rows) < fraud_rate).astype("int64")
        elif spec.kind == "time":
            values = rng.choice(np.array(months, dtype="int64"), size=n_rows)
        elif spec.kind == "binary":
            values = rng.integers(0, 2, size=n_rows, dtype="int64")
        elif spec.kind == "categorical":
            values = rng.choice(np.array(spec.categories, dtype=object), size=n_rows)
        else:
            assert spec.range is not None
            low, high = spec.range
            if spec.missing is not None:
                low = max(low, 0.0)  # draw valid values first, then inject missing codes
            if spec.kind == "integer":
                values = rng.integers(int(low), int(high) + 1, size=n_rows, dtype="int64")
            else:
                values = rng.uniform(low, high, size=n_rows)
            if spec.missing is not None:
                is_missing = rng.random(n_rows) < missing_rate
                if spec.missing.equals is not None:
                    code = spec.missing.equals
                    values = np.where(is_missing, code, values).astype(values.dtype)
                else:
                    negatives = -rng.uniform(0.01, 15.0, size=n_rows)
                    values = np.where(is_missing, negatives, values)
        columns[spec.name] = values

    frame = pd.DataFrame(columns)[specs.names]
    # Guarantee at least one fraud and one legitimate case in every month.
    time, target = specs.time.name, specs.target.name
    for month in months:
        rows = frame.index[frame[time] == month]
        if len(rows) >= 2:
            frame.loc[rows[0], target] = 1
            frame.loc[rows[1], target] = 0
    return frame
