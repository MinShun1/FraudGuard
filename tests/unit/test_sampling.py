"""Row identifiers, the Stage A sampler, undersampling and the sampling manifest."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fraudguard.config import Project
from fraudguard.data.splits import development_row_ids, load_development_frame
from fraudguard.features.sampling import (
    MANIFEST_JSON,
    MANIFEST_MD,
    SampleIntegrityError,
    load_stage_a_sample,
    stage_a_sample,
    undersample,
    write_stage_a_samples,
)
from fraudguard.training_config import load_training_config


def _ordered(applications: pd.DataFrame) -> pd.DataFrame:
    return applications.sort_values("month", kind="stable").reset_index(drop=True)


def test_row_ids_are_positions_in_the_file(data_project: Project, applications) -> None:
    ordered = _ordered(applications)
    development = ordered[ordered["month"] <= 5]
    np.testing.assert_array_equal(development_row_ids(data_project), np.arange(len(development)))
    subset = development_row_ids(data_project, months=(2, 4))
    np.testing.assert_array_equal(
        subset, np.flatnonzero(development["month"].isin([2, 4]).to_numpy())
    )
    frame = load_development_frame(data_project, months=(2, 4))
    pd.testing.assert_frame_equal(frame, ordered.loc[subset].reset_index(drop=True))


def test_row_ids_cannot_reach_the_test_months(data_project: Project) -> None:
    with pytest.raises(ValueError, match="load_test_frame"):
        development_row_ids(data_project, months=[6])


def test_row_ids_need_a_file_ordered_by_month(sandbox: Project, applications) -> None:
    path = sandbox.path(sandbox.data.dataset.processed_path)
    path.parent.mkdir(parents=True)
    applications.to_parquet(path, index=False)  # random month order
    with pytest.raises(ValueError, match="ordered by month"):
        development_row_ids(sandbox)


def _months_and_labels(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    months = np.repeat(np.arange(5), 400)
    labels = (rng.random(months.size) < 0.05).astype(np.int8)
    return np.arange(months.size), labels, months


def test_stage_a_takes_all_fraud_and_a_quarter_of_each_months_legitimate_rows() -> None:
    ids, labels, months = _months_and_labels()
    sample = stage_a_sample(ids, labels, months, fit_months=(0, 1, 2), fraction=0.25, seed=42)
    for month in (0, 1, 2):
        in_month = months == month
        assert np.isin(ids[in_month & (labels == 1)], sample).all()
        legitimate = ids[in_month & (labels == 0)]
        assert np.isin(sample, legitimate).sum() == round(0.25 * len(legitimate))
    # Evaluation months (3 for this fold) and later months are never drawn.
    assert not np.isin(sample, ids[months >= 3]).any()
    assert len(np.unique(sample)) == len(sample)


def test_stage_a_is_deterministic_and_nested_across_folds() -> None:
    ids, labels, months = _months_and_labels()
    fold1 = stage_a_sample(ids, labels, months, fit_months=(0, 1, 2), fraction=0.25, seed=42)
    again = stage_a_sample(ids, labels, months, fit_months=(0, 1, 2), fraction=0.25, seed=42)
    fold2 = stage_a_sample(ids, labels, months, fit_months=(0, 1, 2, 3), fraction=0.25, seed=42)
    other_seed = stage_a_sample(ids, labels, months, fit_months=(0, 1, 2), fraction=0.25, seed=7)
    np.testing.assert_array_equal(fold1, again)
    np.testing.assert_array_equal(fold1, fold2[np.isin(fold2, ids[months <= 2])])
    assert not np.array_equal(fold1, other_seed)


def test_undersampling_keeps_all_fraud_and_adds_no_rows() -> None:
    ids, labels, _ = _months_and_labels()
    chosen = undersample(ids, labels, legitimate_per_fraud=5, seed=1)
    assert np.isin(ids[labels == 1], chosen).all()
    assert len(chosen) == 6 * int(labels.sum()) == len(np.unique(chosen))
    assert np.isin(chosen, ids).all()
    np.testing.assert_array_equal(chosen, undersample(ids, labels, legitimate_per_fraud=5, seed=1))
    with pytest.raises(ValueError, match="legitimate rows"):
        undersample(ids, labels, legitimate_per_fraud=1_000, seed=1)


def test_manifest_records_counts_and_hashes_and_catches_tampering(data_project: Project) -> None:
    manifest = write_stage_a_samples(data_project, load_training_config(data_project))
    assert [fold["fold"] for fold in manifest["folds"]] == [1, 2]
    assert json.loads(data_project.path(MANIFEST_JSON).read_text("utf-8")) == manifest
    assert "Stage A sampling manifest" in data_project.path(MANIFEST_MD).read_text("utf-8")
    assert manifest["evaluation_months_sampled"] is False
    frame = load_development_frame(data_project)
    ids = development_row_ids(data_project)
    for fold, entry in zip(data_project.data.development_folds, manifest["folds"], strict=True):
        sample = load_stage_a_sample(data_project, entry["fold"])
        assert len(sample) == entry["rows"]
        months = frame.loc[np.isin(ids, sample), "month"]
        assert set(months) <= set(fold.fit_months)
        assert not set(months) & set(fold.eval_months)
    first = manifest["folds"][0]
    np.save(data_project.path(first["file"]), load_stage_a_sample(data_project, 1)[:-1])
    with pytest.raises(SampleIntegrityError, match="SHA-256"):
        load_stage_a_sample(data_project, 1)
