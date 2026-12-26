"""Strategies, the S3 prior correction, early stopping (synthetic data only)."""

from __future__ import annotations

import math
import time
import warnings

import numpy as np
import pytest

from fraudguard.config import Project
from fraudguard.evaluation.calibration import brier_score, log_loss
from fraudguard.evaluation.metrics import pr_auc, recall_at_fpr, roc_auc
from fraudguard.features.pipeline import model_inputs, recipe_for
from fraudguard.models.families import accepts_sample_weight, predict_scores
from fraudguard.models.strategies import (
    PRIOR_CORRECTED,
    StrategyChoice,
    fit_pipeline,
    fraud_weight,
    prior_corrected,
    refit_rounds,
    training_rows,
    with_iterations,
)
from fraudguard.training_config import (
    MODEL_TYPES,
    NATIVE_TYPES,
    TrainingConfig,
    load_training_config,
)

SIZE_KEYS = ("n_estimators", "iterations")


@pytest.fixture(scope="module")
def config(project: Project) -> TrainingConfig:
    return load_training_config(project)


def _small(params: dict) -> dict:
    return {key: (20 if key in SIZE_KEYS else value) for key, value in params.items()}


def _inputs(project, config, applications, model_type: str, strategy: str):
    missing_codes, _ = recipe_for(model_type, strategy, config)
    return model_inputs(applications, project, config, missing_codes=missing_codes)


def _choice(strategy: str, model_type: str) -> StrategyChoice:
    weighted = accepts_sample_weight(model_type)
    return {
        "s1": StrategyChoice("s1", fraud_weight=15 if weighted else None, legitimate_per_fraud=2),
        "s2": StrategyChoice("s2", class_weighting="balanced" if weighted else "none"),
        "s3": StrategyChoice("s3", legitimate_per_fraud=5),
    }[strategy]


@pytest.mark.parametrize("strategy", ["s1", "s2", "s3"])
@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_every_type_and_strategy_trains_in_seconds(
    project, config, applications, model_type: str, strategy: str
) -> None:
    features, labels = _inputs(project, config, applications, model_type, strategy)
    params = _small(dict(config.model_types[model_type].worst_case_params))
    started = time.perf_counter()
    result = fit_pipeline(
        model_type, _choice(strategy, model_type), params, features, labels, project, config, seed=1
    )
    scores = result.pipeline.predict_scores(applications)
    assert time.perf_counter() - started < 60
    assert scores.shape == (len(applications),)
    assert np.all((scores >= 0) & (scores <= 1))
    expected_label = PRIOR_CORRECTED if strategy == "s3" else "uncalibrated"
    assert result.pipeline.probability_label == expected_label


def test_stage_a_and_legacy_recipes_train(project, config, applications) -> None:
    features, labels = _inputs(project, config, applications, "random_forest", "stage_a")
    positions = np.arange(len(labels))[::2]
    stage_a = fit_pipeline(
        "random_forest",
        StrategyChoice("stage_a"),
        _small(dict(config.model_types["random_forest"].stage_a_params)),
        features,
        labels,
        project,
        config,
        seed=1,
        stage_a_positions=positions,
    )
    assert stage_a.rows == len(positions)
    legacy_features, legacy_labels = _inputs(project, config, applications, "catboost", "legacy")
    legacy = fit_pipeline(
        "catboost",
        StrategyChoice("legacy", legitimate_per_fraud=2),
        _small(dict(config.legacy_reference.params)),
        legacy_features,
        legacy_labels,
        project,
        config,
        seed=1,
    )
    fraud = int(legacy_labels.sum())
    assert legacy.rows == 4 * fraud  # 2x legitimate, then SMOTE raises fraud to match
    assert legacy.fraud == 2 * fraud


def test_fraud_weights(config) -> None:
    labels = np.array([1] * 10 + [0] * 90)
    assert fraud_weight(StrategyChoice("s1", fraud_weight=15), labels) == 15
    assert fraud_weight(StrategyChoice("s2", class_weighting="balanced"), labels) == 9.0
    assert fraud_weight(StrategyChoice("s2", class_weighting="sqrt_balanced"), labels) == 3.0
    assert fraud_weight(StrategyChoice("s2", class_weighting="none"), labels) == 1.0
    assert fraud_weight(StrategyChoice("stage_a"), labels) == 1.0
    with pytest.raises(ValueError, match="S3 takes no class weights"):
        fraud_weight(StrategyChoice("s3", fraud_weight=10, legitimate_per_fraud=5), labels)


def test_training_rows_per_strategy() -> None:
    labels = np.array([1] * 20 + [0] * 380)
    assert len(training_rows(StrategyChoice("s2"), labels, seed=0).positions) == 400
    s1 = training_rows(StrategyChoice("s1", legitimate_per_fraud=2), labels, seed=0)
    assert len(s1.positions) == 60 and s1.beta is None
    s3 = training_rows(StrategyChoice("s3", legitimate_per_fraud=5), labels, seed=0)
    assert len(s3.positions) == 120
    assert s3.beta == pytest.approx(100 / 380)
    with pytest.raises(ValueError, match="saved sample"):
        training_rows(StrategyChoice("stage_a"), labels, seed=0)
    # A ratio the data cannot meet is refused, never met with fewer rows.
    with pytest.raises(ValueError, match="needs 400 legitimate rows but only 380"):
        training_rows(StrategyChoice("s3", legitimate_per_fraud=20), labels, seed=0)


def test_lightgbm_on_array_features_predicts_without_name_warnings(
    project, config, applications
) -> None:
    features, labels = _inputs(project, config, applications, "lightgbm", "s1")
    result = fit_pipeline(
        "lightgbm",
        StrategyChoice("s1", fraud_weight=15, legitimate_per_fraud=2),
        {"n_estimators": 20},
        features,
        labels,
        project,
        config,
        seed=1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        scores = result.pipeline.predict_scores(applications)
    assert scores.shape == (len(applications),)


# ----------------------------------------------------------- S3 correction (tests 1-3)


def _known_logistic(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    true_log_odds = -4.0 + 1.2 * x[:, 0] - 0.8 * x[:, 1]
    labels = (rng.random(n) < 1 / (1 + np.exp(-true_log_odds))).astype(int)
    return x, labels


def test_s3_correction_recovers_the_true_intercept_and_rate() -> None:
    """Test 1: fitted on a beta = 0.1 sample, the corrected model matches the population."""
    from sklearn.linear_model import LogisticRegression

    x, labels = _known_logistic(0, 200_000)
    rng = np.random.default_rng(1)
    kept = (labels == 1) | (rng.random(len(labels)) < 0.1)
    beta = ((labels == 0) & kept).sum() / (labels == 0).sum()
    model = LogisticRegression(C=np.inf, max_iter=1000).fit(x[kept], labels[kept])
    assert model.intercept_[0] + math.log(beta) == pytest.approx(-4.0, abs=0.1)
    holdout_x, holdout_labels = _known_logistic(2, 200_000)
    sample_probabilities = model.predict_proba(holdout_x)[:, 1]
    corrected = prior_corrected(sample_probabilities, math.log(beta))
    assert corrected.mean() == pytest.approx(holdout_labels.mean(), rel=0.05)
    # Correcting twice is wrong, and the same check catches it.
    twice = prior_corrected(corrected, math.log(beta))
    assert twice.mean() != pytest.approx(holdout_labels.mean(), rel=0.05)
    # Uncorrected sample probabilities overstate the rate badly.
    assert sample_probabilities.mean() > 3 * holdout_labels.mean()


def test_s3_pipeline_applies_the_correction_exactly_once(project, config, applications) -> None:
    """Test 2: the pipeline's output equals sigma(logit(p_s) + ln beta), applied once."""
    features, labels = _inputs(project, config, applications, "logistic_regression", "s3")
    result = fit_pipeline(
        "logistic_regression",
        StrategyChoice("s3", legitimate_per_fraud=5),
        {"max_iter": 2000, "C": 1.0},
        features,
        labels,
        project,
        config,
        seed=3,
    )
    pipeline = result.pipeline
    assert pipeline.log_beta == pytest.approx(math.log(result.beta))
    raw = predict_scores(
        "logistic_regression", pipeline.model, pipeline.preprocessor.transform(features)
    )
    np.testing.assert_array_equal(pipeline.raw_scores(features), raw)  # rankings use these
    np.testing.assert_allclose(
        pipeline.score_features(features), prior_corrected(raw, pipeline.log_beta)
    )
    exact = raw.astype(np.float64)  # the model may score in float32; compare in float64
    sigmoid_form = 1 / (1 + np.exp(-(np.log(exact / (1 - exact)) + pipeline.log_beta)))
    np.testing.assert_allclose(pipeline.score_features(features), sigmoid_form, rtol=1e-10)
    np.testing.assert_allclose(
        pipeline.predict_scores(applications), pipeline.score_features(features)
    )


def _candidates(seed: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    labels = (rng.random(5000) < 0.05).astype(int)
    labels[:2] = [0, 1]
    scores = {
        name: 1 / (1 + np.exp(-(rng.normal(size=5000) + strength * labels - 3)))
        for name, strength in (("a", 2.0), ("b", 1.9), ("c", 1.2))
    }
    return labels, scores


def test_a_constant_log_odds_shift_keeps_rank_metrics_but_not_probability_metrics() -> None:
    """Test 3 and the revision-5 check: ranking metrics unchanged, Brier and log loss change."""
    labels, scores = _candidates(4)
    probabilities = scores["a"]
    shifted = prior_corrected(probabilities, math.log(0.1))
    assert np.array_equal(
        np.argsort(probabilities, kind="stable"), np.argsort(shifted, kind="stable")
    )
    assert recall_at_fpr(labels, shifted).recall == recall_at_fpr(labels, probabilities).recall
    assert roc_auc(labels, shifted) == roc_auc(labels, probabilities)
    assert pr_auc(labels, shifted) == pytest.approx(pr_auc(labels, probabilities))
    assert brier_score(labels, shifted) != pytest.approx(brier_score(labels, probabilities))
    assert log_loss(labels, shifted) != pytest.approx(log_loss(labels, probabilities))


def test_the_prior_correction_is_exact_at_the_extremes() -> None:
    p = np.array([0.0, 1e-300, 1e-17, 1e-15, 1e-9, 0.3, 0.5, 1 - 1e-12, 1 - 2**-53, 1.0])
    corrected = prior_corrected(p, math.log(0.1))
    assert corrected[0] == 0.0 and corrected[-1] == 1.0
    assert np.all(np.isfinite(corrected))
    assert np.all(np.diff(corrected) > 0)  # no clipping, so no ties at either end
    interior = slice(4, 8)
    expected = 1 / (1 + np.exp(-(np.log(p[interior] / (1 - p[interior])) + math.log(0.1))))
    np.testing.assert_allclose(corrected[interior], expected, rtol=1e-12)


# ------------------------------------------------------------------- early stopping


@pytest.mark.parametrize("model_type", sorted(NATIVE_TYPES))
def test_early_stopping_on_roc_auc_records_the_rounds_used(
    project, config, applications, model_type: str
) -> None:
    features, labels = _inputs(project, config, applications, model_type, "s2")
    months = applications["month"].to_numpy()
    fit, evaluate = months <= 3, months == 4
    params = dict(config.model_types[model_type].tuning_fixed) | {"learning_rate": 0.2}
    result = fit_pipeline(
        model_type,
        StrategyChoice("s2", class_weighting="none"),
        params,
        features[fit],
        labels[fit],
        project,
        config,
        seed=5,
        early_stopping_data=(features[evaluate], labels[evaluate]),
    )
    size = params.get("n_estimators", params.get("iterations"))
    assert result.iterations is not None and 1 <= result.iterations < size
    # The recorded value is a COUNT of boosting rounds (best round included), the same for
    # every library, and it is exactly the number of rounds the fitted model predicts with.
    model = result.pipeline.model
    rows = result.pipeline.preprocessor.transform(features[evaluate])
    default = model.predict_proba(rows)[:, 1]
    if model_type == "catboost":
        assert model.get_best_iteration() + 1 == result.iterations == model.tree_count_
    elif model_type == "lightgbm":
        assert model.booster_.best_iteration == result.iterations  # LightGBM counts from 1
        explicit = model.predict_proba(rows, num_iteration=result.iterations)[:, 1]
        np.testing.assert_array_equal(default, explicit)
    else:
        assert model.best_iteration + 1 == result.iterations  # XGBoost indexes from 0
        explicit = model.predict_proba(rows, iteration_range=(0, result.iterations))[:, 1]
        np.testing.assert_array_equal(default, explicit)


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ([100, 101], 101),  # x.5 rounds up (Python's round() would give 100)
        ([101, 102], 102),
        ([100, 102], 101),
        ([99, 100], 100),
        ([4, 5], 5),
        ([1, 2, 2], 2),
        ([7], 7),
    ],
)
def test_refit_rounds_is_the_mean_count_with_halves_rounded_up(counts, expected) -> None:
    assert refit_rounds(counts) == expected


@pytest.mark.parametrize("counts", [[], [100, None], [0, 10], [-5, 10]])
def test_refit_rounds_refuses_missing_or_invalid_counts(counts) -> None:
    with pytest.raises(ValueError, match="best iteration counts"):
        refit_rounds(counts)


def test_with_iterations_sets_the_boosting_size() -> None:
    assert with_iterations("lightgbm", {"n_estimators": 3000, "a": 1}, 250) == {
        "n_estimators": 250,
        "a": 1,
    }
    assert with_iterations("catboost", {"iterations": 2000}, 300) == {"iterations": 300}
    assert with_iterations("knn", {"n_neighbors": 5}, 10) == {"n_neighbors": 5}
