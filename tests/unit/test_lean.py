"""Lean data types: float32 numbers, fixed categories, per-feature missing mapping."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraudguard.config import Project
from fraudguard.data.lean import to_lean_dtypes


def test_dtypes_are_lean(project: Project, applications: pd.DataFrame) -> None:
    lean = to_lean_dtypes(applications, project.features)
    for spec in project.features.columns:
        dtype = lean[spec.name].dtype
        if spec.kind in ("target", "time", "binary"):
            assert dtype == np.int8, spec.name
        elif spec.kind == "categorical":
            assert isinstance(dtype, pd.CategoricalDtype), spec.name
            assert list(dtype.categories) == list(spec.categories or ()), spec.name
        else:
            assert dtype == np.float32, spec.name
    assert lean.memory_usage(deep=True).sum() < applications.memory_usage(deep=True).sum() / 2


def test_values_are_preserved(project: Project, applications: pd.DataFrame) -> None:
    lean = to_lean_dtypes(applications, project.features)
    for spec in project.features.columns:
        original, converted = applications[spec.name], lean[spec.name]
        if spec.kind == "categorical":
            assert (converted.astype("object") == original).all()
        else:
            np.testing.assert_allclose(
                converted.to_numpy(dtype="float64"), original.to_numpy(dtype="float64"), rtol=1e-6
            )


def test_categories_are_fixed_across_subsets(project: Project, applications) -> None:
    only_aa = applications[applications["payment_type"] == "AA"]
    lean_all = to_lean_dtypes(applications, project.features)
    lean_subset = to_lean_dtypes(only_aa, project.features)
    assert lean_all["payment_type"].dtype == lean_subset["payment_type"].dtype


def test_unknown_category_becomes_missing(project: Project, applications) -> None:
    frame = applications.copy()
    frame.loc[frame.index[0], "device_os"] = "beos"
    lean = to_lean_dtypes(frame, project.features)
    assert pd.isna(lean.loc[frame.index[0], "device_os"])


def test_missing_codes_are_mapped_per_feature(project: Project, applications) -> None:
    frame = applications.copy()
    first = frame.index[0]
    frame.loc[first, ["velocity_6h", "credit_risk_score"]] = [-5.0, -100]
    frame.loc[first, "bank_months_count"] = -1
    frame.loc[first, "intended_balcon_amount"] = -0.5
    frame.loc[frame.index[1], ["intended_balcon_amount", "bank_months_count"]] = [0.0, 0]
    lean = to_lean_dtypes(frame, project.features, map_missing=True)
    # Valid negative values stay; codes become NaN only in the coded columns.
    assert lean.loc[first, "velocity_6h"] == -5.0
    assert lean.loc[first, "credit_risk_score"] == -100
    assert np.isnan(lean.loc[first, "bank_months_count"])
    assert np.isnan(lean.loc[first, "intended_balcon_amount"])
    # Zero is a valid value everywhere.
    assert lean.loc[frame.index[1], "intended_balcon_amount"] == 0.0
    assert lean.loc[frame.index[1], "bank_months_count"] == 0
    # Without mapping, codes are kept as values.
    raw = to_lean_dtypes(frame, project.features)
    assert raw.loc[first, "bank_months_count"] == -1


def test_input_is_not_modified_and_extra_columns_survive(project: Project, applications) -> None:
    frame = applications.copy()
    frame["extra"] = 1
    before = frame.copy()
    lean = to_lean_dtypes(frame, project.features, map_missing=True)
    pd.testing.assert_frame_equal(frame, before)
    assert (lean["extra"] == 1).all()
