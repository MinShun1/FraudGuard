"""configs/training.yaml and configs/policy.yaml: approved rules are enforced on load."""

from __future__ import annotations

import copy
from typing import Any

import pytest
import yaml

from fraudguard.config import ConfigError, Project
from fraudguard.training_config import (
    ASSUMPTION_NAMES,
    MODEL_TYPES,
    POLICY_CONFIG,
    TRAINING_CONFIG,
    load_policy_config,
    load_training_config,
    parse_policy_config,
    parse_training_config,
)
from tests.conftest import ROOT

# The original notebook's settings (cell 23 of 2_Notebook/credit-fraud-analytics.ipynb),
# translated to the configuration's names. Stage A must use exactly these.
NOTEBOOK_STAGE_A_PARAMS: dict[str, dict[str, Any]] = {
    "random_forest": {"n_estimators": 300, "max_depth": 10, "class_weight": "balanced"},
    "lightgbm": {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": -1,
        "class_weight": "balanced",
    },
    "catboost": {
        "iterations": 500,
        "learning_rate": 0.1,
        "depth": 6,
        "class_weights": [1, 15],
        "eval_metric": "AUC",
    },
    "logistic_regression": {"max_iter": 2000, "class_weight": "balanced"},
    "xgboost": {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 6,
        "scale_pos_weight": 15,
        "eval_metric": "auc",
    },
    "extra_trees": {"n_estimators": 300, "max_depth": 10, "class_weight": "balanced"},
    "gradient_boosting": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3},
    "adaboost": {"n_estimators": 500, "learning_rate": 0.05},
    "knn": {"n_neighbors": 5, "weights": "distance"},
    "balanced_bagging": {
        "n_estimators": 100,
        "sampling_strategy": "auto",
        "replacement": False,
        "estimator_max_depth": 6,
    },
}
# The notebook's tuned CatBoost (cell 26), used by the legacy reference.
NOTEBOOK_TUNED_CATBOOST = {
    "iterations": 500,
    "learning_rate": 0.1,
    "depth": 10,
    "l2_leaf_reg": 1,
    "border_count": 128,
    "class_weights": [1, 10],
    "eval_metric": "AUC",
}
# The twelve one-at-a-time scenarios listed in the approved plan (section 2.5), plus r = 0.8
# from the plan's r table, which brings the count to the approved thirteen.
APPROVED_SCENARIOS = {
    ("review_effectiveness", 0.5),
    ("review_effectiveness", 0.7),
    ("review_effectiveness", 0.8),
    ("review_effectiveness", 1.0),
    ("cost_missed_fraud", 2_500_000),
    ("cost_missed_fraud", 10_000_000),
    ("cost_declined_legitimate", 500_000),
    ("cost_declined_legitimate", 2_000_000),
    ("cost_review", 25_000),
    ("cost_review", 100_000),
    ("review_capacity", 0.01),
    ("review_capacity", 0.02),
    ("review_capacity", 0.10),
}


@pytest.fixture(scope="module")
def raw_training() -> dict[str, Any]:
    return yaml.safe_load((ROOT / TRAINING_CONFIG).read_text("utf-8"))


@pytest.fixture(scope="module")
def raw_policy() -> dict[str, Any]:
    return yaml.safe_load((ROOT / POLICY_CONFIG).read_text("utf-8"))


def _changed(raw: dict[str, Any], dotted: str, value: Any) -> dict[str, Any]:
    result = copy.deepcopy(raw)
    *parents, leaf = dotted.split(".")
    node = result
    for key in parents:
        node = node[key]
    node[leaf] = value
    return result


# ------------------------------------------------------------------ the committed configs


def test_committed_configs_validate(project: Project) -> None:
    training = load_training_config(project)
    policy = load_policy_config(project)
    assert set(training.model_types) == set(MODEL_TYPES)
    assert len(policy.scenarios) == 13


def test_stage_a_uses_the_notebook_settings(project: Project) -> None:
    training = load_training_config(project)
    for model_type, expected in NOTEBOOK_STAGE_A_PARAMS.items():
        assert training.model_types[model_type].stage_a_params == expected, model_type
    assert training.legacy_reference.params == NOTEBOOK_TUNED_CATBOOST
    # Notebook cell 19: target encoding for four columns, one-hot for `source`.
    notebook_target = ("payment_type", "employment_status", "housing_status", "device_os")
    for encoding in (training.legacy_reference, training.strategies.s1_original_corrected):
        assert encoding.target_encoded_columns == notebook_target
        assert encoding.one_hot_columns == ("source",)


def test_approved_design_values(project: Project) -> None:
    training = load_training_config(project)
    assert training.stage_a.sample.legitimate_fraction == 0.25
    assert training.stage_a.stability_check.top_k == 4
    assert training.strategies.s1_original_corrected.smote is False
    assert training.strategies.s1_original_corrected.fraud_class_weights == (10, 15, 20)
    assert training.strategies.s3_undersampled_corrected.legitimate_per_fraud_options == (
        5,
        10,
        20,
    )
    assert training.tuning.pruning is False
    assert (training.tuning.max_trials, training.tuning.min_trials) == (25, 10)
    assert training.tuning.time_limit_minutes == 45
    assert training.tuning.early_stopping.metric == "roc_auc"
    assert training.metrics.max_fpr == 0.05
    assert training.metrics.bootstrap.resamples == 1000
    assert training.calibration.folds == 5
    assert training.resources.on_budget_exceeded == "stop_and_ask"
    assert training.lean_dtypes is True
    # Owner decision after M1: report after the stability check; stop above 8.5 hours.
    assert training.stage_b_checkpoint.report_after == "stability_check"
    assert training.stage_b_checkpoint.max_estimated_hours == 8.5
    assert training.stage_b_checkpoint.on_exceed == "stop_and_ask"


def test_every_policy_assumption_is_labelled_simulated(project: Project) -> None:
    policy = load_policy_config(project)
    assert "simulated" in policy.label
    for name in ASSUMPTION_NAMES:
        assert getattr(policy.assumptions, name).status == "simulated"
    # Owner's condition when approving r = 0.8: r is never presented as measured.
    assert "not an empirically measured" in policy.assumptions.review_effectiveness.description


def test_policy_headline_and_scenarios_are_the_approved_ones(project: Project) -> None:
    policy = load_policy_config(project)
    assert policy.assumptions.values() == {
        "cost_missed_fraud": 5_000_000,
        "cost_review": 50_000,
        "cost_declined_legitimate": 1_000_000,
        "review_effectiveness": 0.9,
        "review_capacity": 0.05,
    }
    changes = {next(iter(scenario.change.items())) for scenario in policy.scenarios}
    assert changes == APPROVED_SCENARIOS
    assert policy.scenario_values("r_1_0_notebook")["review_effectiveness"] == 1.0


# --------------------------------------------------------------- rules enforced on load


@pytest.mark.parametrize(
    ("dotted", "value", "message"),
    [
        ("strategies.s1_original_corrected.smote", True, "must not use SMOTE"),
        ("strategies.s3_undersampled_corrected.class_weighting", "balanced", "class weights"),
        ("tuning.pruning", True, "pruning is not allowed"),
        ("tuning.n_jobs", 2, "one at a time"),
        ("tuning.min_trials", 5, "at least 10 trials"),
        ("tuning.max_trials", 9, "at least min_trials"),
        ("tuning.early_stopping.metric", "logloss", "must use ROC-AUC"),
        ("tuning.early_stopping.applies_to", ["knn"], "boosting libraries only"),
        ("stage_c.training_data", "sampled", "full prescribed training data"),
        ("stage_c.finalists", 4, "finalists"),
        ("stage_a.evaluation_months_sampled", True, "never sampled"),
        ("legacy_reference.candidate", True, "never a candidate"),
        ("resources.on_budget_exceeded", "reduce_sample", "stop_and_ask"),
        ("resources.max_parallel_jobs", 2, "one at a time"),
        ("calibration.policy_fitting_uses", "in_sample", "out-of-fold"),
        ("calibration.nested_estimates", True, "Extra inputs"),  # dropped by protocol A2.1
        ("lean_dtypes", False, "lean data types"),
        ("metrics.bootstrap.stratified", False, "separately"),
        ("model_types.lightgbm.preprocessing", "impute_onehot", "native preprocessing"),
        ("stage_b_checkpoint.on_exceed", "continue", "owner decides"),
        ("stage_b_checkpoint.max_estimated_hours", 0, "positive"),
        ("latency.repeats", 4, "odd number"),
        ("latency.rows", 10, "at least 100 rows"),
    ],
)
def test_breaking_an_approved_rule_is_rejected(
    project: Project, raw_training: dict[str, Any], dotted: str, value: Any, message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        parse_training_config(_changed(raw_training, dotted, value), project)


def test_worst_case_point_must_lie_in_the_search_space(
    project: Project, raw_training: dict[str, Any]
) -> None:
    raw = _changed(raw_training, "model_types.catboost.worst_case_params.depth", 12)
    with pytest.raises(ConfigError, match="outside its search space"):
        parse_training_config(raw, project)
    raw = copy.deepcopy(raw_training)
    del raw["model_types"]["xgboost"]["worst_case_params"]["max_depth"]
    with pytest.raises(ConfigError, match="worst_case_params"):
        parse_training_config(raw, project)


def test_a_model_type_cannot_be_dropped(project: Project, raw_training: dict[str, Any]) -> None:
    raw = copy.deepcopy(raw_training)
    del raw["model_types"]["knn"]
    with pytest.raises(ConfigError, match="ten types"):
        parse_training_config(raw, project)


def test_unknown_keys_are_rejected(project: Project, raw_training: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match="Extra inputs"):
        parse_training_config(_changed(raw_training, "tuning.pruner", "median"), project)


@pytest.mark.parametrize(
    ("dotted", "value", "message"),
    [
        ("data.dropped_features", ["not_a_column"], "unknown column"),
        ("data.excluded_columns", [], "time column"),
        ("pilot.fold", 3, "pilot.fold"),
        ("leakage_diagnostic.months", [0, 1, 2, 3, 4, 5], "training months only"),
        ("legacy_reference.one_hot_columns", [], "split the categorical"),
        ("strategies.s1_original_corrected.one_hot_columns", ["source", "device_os"], "split"),
    ],
)
def test_config_must_agree_with_the_project(
    project: Project, raw_training: dict[str, Any], dotted: str, value: Any, message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        parse_training_config(_changed(raw_training, dotted, value), project)


@pytest.mark.parametrize(
    ("dotted", "value", "message"),
    [
        ("assumptions.review_effectiveness.status", "observed", "simulated"),
        ("label", "expected business impact", "simulated"),
        ("assumptions.review_effectiveness.value", 1.2, r"\(0, 1\]"),
        ("assumptions.review_capacity.value", 0, r"\(0, 1\)"),
        ("assumptions.cost_review.value", -5, "positive"),
    ],
)
def test_policy_rules_are_enforced(
    raw_policy: dict[str, Any], dotted: str, value: Any, message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        parse_policy_config(_changed(raw_policy, dotted, value))


@pytest.mark.parametrize(
    ("scenario", "message"),
    [
        ({"name": "two", "change": {"review_capacity": 0.2, "cost_review": 1}}, "exactly one"),
        ({"name": "odd", "change": {"interest_rate": 0.1}}, "unknown assumption"),
        ({"name": "same", "change": {"review_effectiveness": 0.9}}, "headline value"),
        ({"name": "r_0_5", "change": {"review_capacity": 0.3}}, "unique"),
        ({"name": "dup", "change": {"review_effectiveness": 0.5}}, "same change"),
    ],
)
def test_scenario_rules_are_enforced(
    raw_policy: dict[str, Any], scenario: dict[str, Any], message: str
) -> None:
    raw = copy.deepcopy(raw_policy)
    raw["scenarios"].append(scenario)
    with pytest.raises(ConfigError, match=message):
        parse_policy_config(raw)
