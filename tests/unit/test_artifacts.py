"""Saved pipelines: metadata, latency, identical predictions after reload, tamper checks."""

from __future__ import annotations

import numpy as np
import pytest

from fraudguard.config import Project
from fraudguard.features.pipeline import model_inputs, pipeline_steps, recipe_for
from fraudguard.models.artifacts import (
    CATBOOST_FILE,
    METADATA_FILE,
    PIPELINE_FILE,
    ArtifactIntegrityError,
    build_metadata,
    load_pipeline,
    measure_latency,
    save_pipeline,
)
from fraudguard.models.strategies import StrategyChoice, fit_pipeline
from fraudguard.training_config import load_training_config

REQUIRED_METADATA = {
    "format",
    "name",
    "model_version",
    "created_utc",
    "stage",
    "model_type",
    "strategy",
    "choice",
    "params",
    "probability_label",
    "features",
    "missing_codes",
    "recipe",
    "preprocessing_steps",
    "synthetic_oversampling",
    "latency",
    "training",
    "metrics",
    "provenance",
    "files",
}


def _fit(project, applications, model_type: str, strategy: str, choice: StrategyChoice):
    config = load_training_config(project)
    missing_codes, _ = recipe_for(model_type, strategy, config)
    features, labels = model_inputs(applications, project, config, missing_codes=missing_codes)
    params = {
        "catboost": {"iterations": 30, "depth": 4},
        "lightgbm": {"n_estimators": 30},
        "random_forest": {"n_estimators": 20, "max_depth": 6},
    }[model_type]
    return (
        config,
        params,
        fit_pipeline(model_type, choice, params, features, labels, project, config, seed=2),
    )


@pytest.mark.parametrize(
    ("model_type", "strategy", "choice"),
    [
        ("catboost", "s2", StrategyChoice("s2", class_weighting="balanced")),
        ("lightgbm", "s3", StrategyChoice("s3", legitimate_per_fraud=5)),
        ("random_forest", "s1", StrategyChoice("s1", fraud_weight=10, legitimate_per_fraud=2)),
    ],
)
def test_saved_pipelines_reload_and_predict_identically(
    project: Project, applications, tmp_path, model_type, strategy, choice
) -> None:
    config, params, result = _fit(project, applications, model_type, strategy, choice)
    latency = measure_latency(result.pipeline, applications, config.latency, threads=2)
    metadata = build_metadata(
        result.pipeline,
        name=f"{model_type}/{strategy}",
        stage="test",
        choice=choice,
        params=params,
        project=project,
        config=config,
        training={"rows": result.rows},
        metrics={},
        latency=latency,
    )
    save_pipeline(tmp_path / "model", result.pipeline, metadata)
    loaded, stored = load_pipeline(tmp_path / "model")
    np.testing.assert_array_equal(
        loaded.predict_scores(applications), result.pipeline.predict_scores(applications)
    )
    assert set(stored) >= REQUIRED_METADATA
    assert stored["preprocessing_steps"] == pipeline_steps(model_type, strategy, config)
    assert stored["latency"]["ms_per_1000_rows"] > 0
    assert stored["latency"]["rows"] == min(config.latency.rows, len(applications))
    assert (tmp_path / "model" / CATBOOST_FILE).is_file() == (model_type == "catboost")
    assert stored["probability_label"] == result.pipeline.probability_label


def test_a_tampered_file_is_refused(project: Project, applications, tmp_path) -> None:
    choice = StrategyChoice("s2", class_weighting="none")
    config, params, result = _fit(project, applications, "lightgbm", "s2", choice)
    latency = measure_latency(result.pipeline, applications, config.latency, threads=2)
    metadata = build_metadata(
        result.pipeline, name="lgbm", stage="test", choice=choice, params=params,
        project=project, config=config, training={}, metrics={}, latency=latency,
    )  # fmt: skip
    save_pipeline(tmp_path / "model", result.pipeline, metadata)
    path = tmp_path / "model" / PIPELINE_FILE
    path.write_bytes(path.read_bytes() + b"\x00")
    with pytest.raises(ArtifactIntegrityError, match=PIPELINE_FILE):
        load_pipeline(tmp_path / "model")
    assert (tmp_path / "model" / METADATA_FILE).is_file()
