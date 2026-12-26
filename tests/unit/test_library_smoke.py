"""Smoke tests of the Phase 2 libraries on the locked NumPy 2 environment (milestone M1).

Every model type is built from its real configured parameters and fitted on tiny synthetic
data; the boosting libraries also return native SHAP values that add up to their raw output,
which the explainability plan relies on. Runs in seconds and uses no real data.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd
import pytest

import fraudguard  # noqa: F401  # sets the MLflow privacy defaults before mlflow is imported
from fraudguard.config import Project
from fraudguard.models.families import (
    accepts_sample_weight,
    build_estimator,
    predict_scores,
    threads_only,
)
from fraudguard.training_config import MODEL_TYPES, NATIVE_TYPES, load_training_config

SIZE_PARAMS = ("n_estimators", "iterations")


def _toy(n_rows: int = 600, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Native frame (categorical + NaN), all-numeric frame, and labels with a real signal."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n_rows).astype("float32")
    x2 = rng.normal(size=n_rows).astype("float32")
    category = rng.choice(np.array(["a", "b", "c"]), size=n_rows)
    logit = 1.5 * x1 + np.where(category == "a", 1.0, -0.5) - 1.5
    labels = (rng.random(n_rows) < 1 / (1 + np.exp(-logit))).astype("int8")
    with_missing = x2.copy()
    with_missing[rng.random(n_rows) < 0.1] = np.nan
    native = pd.DataFrame(
        {
            "x1": x1,
            "x2": with_missing,
            "cat": pd.Categorical(category, categories=["a", "b", "c"]),
        }
    )
    numeric = pd.DataFrame({"x1": x1, "x2": x2, "cat_a": (category == "a").astype("float32")})
    return native, numeric, labels


def _fit(model_type: str, params: dict[str, Any], seed: int = 42) -> Any:
    """Fit on one synthetic sample and score a separate one."""
    native, numeric, labels = _toy()
    holdout_native, holdout_numeric, _ = _toy(seed=1)
    model = build_estimator(model_type, params, seed=seed, threads=2)
    native_type = model_type in NATIVE_TYPES
    with threads_only(2):
        if model_type == "catboost":
            model.fit(native, labels, cat_features=["cat"])
        else:
            model.fit(native if native_type else numeric, labels)
        scores = predict_scores(
            model_type, model, holdout_native if native_type else holdout_numeric
        )
    return model, scores


def _shrunk(params: dict[str, Any]) -> dict[str, Any]:
    """Same parameters with the ensemble size cut to 20, to keep the smoke test fast."""
    return {key: (20 if key in SIZE_PARAMS else value) for key, value in params.items()}


def test_numpy_is_version_2() -> None:
    assert int(np.__version__.split(".")[0]) >= 2


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_every_type_fits_with_its_notebook_parameters(project: Project, model_type: str) -> None:
    params = load_training_config(project).model_types[model_type].stage_a_params
    _, scores = _fit(model_type, params)
    assert scores.shape == (600,)
    assert np.all((scores >= 0) & (scores <= 1))
    assert len(np.unique(scores)) > 2


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_every_worst_case_parameter_set_is_accepted(project: Project, model_type: str) -> None:
    params = load_training_config(project).model_types[model_type].worst_case_params
    _, scores = _fit(model_type, _shrunk(params))
    assert np.all((scores >= 0) & (scores <= 1))


@pytest.mark.parametrize(
    "model_type", ["random_forest", "extra_trees", "catboost", "lightgbm", "xgboost"]
)
def test_fixed_seed_and_threads_give_identical_scores(project: Project, model_type: str) -> None:
    params = _shrunk(load_training_config(project).model_types[model_type].stage_a_params)
    _, first = _fit(model_type, params)
    _, second = _fit(model_type, params)
    np.testing.assert_array_equal(first, second)


def test_forest_scoring_restores_the_thread_setting() -> None:
    model, _ = _fit("random_forest", {"n_estimators": 10})
    assert model.n_jobs == 2


def test_sample_weights_are_accepted_where_declared(project: Project) -> None:
    native, numeric, labels = _toy()
    weights = np.where(labels == 1, 5.0, 1.0)
    config = load_training_config(project)
    for model_type in MODEL_TYPES:
        if not accepts_sample_weight(model_type):
            continue
        params = _shrunk(config.model_types[model_type].stage_a_params)
        model = build_estimator(model_type, params, seed=1, threads=2)
        features = native if model_type in NATIVE_TYPES else numeric
        extra = {"cat_features": ["cat"]} if model_type == "catboost" else {}
        with threads_only(2):
            model.fit(features, labels, sample_weight=weights, **extra)


def test_unknown_model_type_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown model type"):
        build_estimator("svm", {}, seed=0, threads=1)


def test_catboost_native_shap_adds_up_to_raw_output() -> None:
    from catboost import Pool

    model, _ = _fit("catboost", {"iterations": 30, "depth": 3})
    native, _, _ = _toy()
    pool = Pool(native, cat_features=["cat"])
    shap = model.get_feature_importance(pool, type="ShapValues")
    raw = model.predict(native, prediction_type="RawFormulaVal")
    np.testing.assert_allclose(shap.sum(axis=1), raw, rtol=1e-5, atol=1e-6)


def test_lightgbm_native_shap_adds_up_to_raw_output() -> None:
    model, _ = _fit("lightgbm", {"n_estimators": 30})
    native, _, _ = _toy()
    contributions = model.predict(native, pred_contrib=True)
    raw = model.predict(native, raw_score=True)
    np.testing.assert_allclose(contributions.sum(axis=1), raw, rtol=1e-5, atol=1e-6)


def test_xgboost_native_shap_adds_up_to_raw_output() -> None:
    import xgboost

    model, _ = _fit("xgboost", {"n_estimators": 30, "max_depth": 3})
    native, _, _ = _toy()
    matrix = xgboost.DMatrix(native, enable_categorical=True)
    contributions = model.get_booster().predict(matrix, pred_contribs=True)
    raw = model.get_booster().predict(matrix, output_margin=True)
    np.testing.assert_allclose(contributions.sum(axis=1), raw, rtol=1e-4, atol=1e-5)


def test_smote_and_target_encoder_run() -> None:
    from category_encoders import TargetEncoder
    from imblearn.over_sampling import SMOTE

    native, numeric, labels = _toy()
    _, resampled_labels = SMOTE(random_state=42).fit_resample(numeric, labels)
    assert int(resampled_labels.sum()) * 2 == len(resampled_labels)
    frame = pd.DataFrame({"cat": native["cat"].astype("object")})
    encoded = TargetEncoder(cols=["cat"]).fit_transform(frame, labels)
    assert encoded["cat"].between(0, 1).all()


def test_optuna_tpe_without_pruning_is_reproducible() -> None:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def run() -> list[float]:
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=0),
            pruner=optuna.pruners.NopPruner(),
        )
        study.optimize(lambda trial: -((trial.suggest_float("x", -3, 3) - 1) ** 2), n_trials=12)
        return [trial.params["x"] for trial in study.trials]

    assert run() == run()


def test_mlflow_logs_to_a_local_sqlite_store(tmp_path) -> None:
    import os

    import mlflow
    from mlflow.tracking import MlflowClient

    assert os.environ.get("MLFLOW_DISABLE_TELEMETRY", "").lower() in {"true", "1"}
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    try:
        experiment = mlflow.create_experiment(
            "smoke", artifact_location=(tmp_path / "artifacts").as_uri()
        )
        with mlflow.start_run(experiment_id=experiment) as run:
            mlflow.log_param("model_type", "catboost")
            mlflow.log_metric("recall_at_fpr", 0.5)
        stored = MlflowClient(tracking_uri=uri).get_run(run.info.run_id)
        assert stored.data.params["model_type"] == "catboost"
        assert stored.data.metrics["recall_at_fpr"] == 0.5
    finally:
        mlflow.set_tracking_uri("")


def test_matplotlib_renders_without_a_display() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots()
    axis.plot([0, 1], [0, 1])
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    plt.close(figure)
    assert buffer.getvalue()[:8] == b"\x89PNG\r\n\x1a\n"
