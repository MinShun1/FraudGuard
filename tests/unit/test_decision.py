"""Calibration, decision policy, explanations and the frozen package (synthetic data only)."""

from __future__ import annotations

import dataclasses
import itertools
import json

import numpy as np
import pandas as pd
import pytest

from fraudguard.config import Project
from fraudguard.decision import package, stage
from fraudguard.decision.calibrator import (
    FINAL,
    OUT_OF_FOLD,
    CalibratedProbabilities,
    PlattCalibrator,
    cross_fit,
    fit_calibrator,
)
from fraudguard.decision.explain import explain, global_importance
from fraudguard.decision.policy import (
    APPROVE,
    DECLINE,
    PRICE_TOLERANCE,
    REVIEW,
    Assumptions,
    Policy,
    decide,
    fit_policy,
    outcomes,
    policy_for,
    review_top_share,
)
from fraudguard.features.pipeline import model_inputs
from fraudguard.freeze import FrozenManifestError, verify_manifest
from fraudguard.models.artifacts import build_metadata, save_pipeline
from fraudguard.models.strategies import StrategyChoice, fit_pipeline, fixed_choice
from fraudguard.training_config import load_policy_config, load_training_config
from tests.synthetic import make_applications


@pytest.fixture
def headline(project: Project) -> Assumptions:
    return Assumptions(**load_policy_config(project).assumptions.values())


def _scores(n: int = 4_000, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < 0.05).astype(int)
    log_odds = rng.normal(-2 + 2.0 * labels, 1.0)
    return 1 / (1 + np.exp(-log_odds)), labels


def _oof(values) -> CalibratedProbabilities:
    return CalibratedProbabilities(np.asarray(values, dtype=np.float64), OUT_OF_FOLD)


# ------------------------------------------------------------------------- calibration


def test_every_out_of_fold_probability_excludes_its_own_row() -> None:
    raw, labels = _scores()
    result = cross_fit(raw, labels, folds=5, seed=7)
    assert result.probabilities.source == OUT_OF_FOLD
    for index in range(5):
        held_out = result.fold == index
        refit = fit_calibrator(raw[~held_out], labels[~held_out])
        assert refit == result.calibrators[index]
        np.testing.assert_array_equal(
            result.probabilities.values[held_out], refit.probabilities(raw[held_out]).values
        )
        assert abs(labels[held_out].sum() - labels.sum() / 5) <= 1  # stratified


def test_the_final_calibrator_keeps_the_ranking_and_matches_the_fraud_rate() -> None:
    raw, labels = _scores()
    calibrator = fit_calibrator(raw, labels)
    probabilities = calibrator.probabilities(raw)
    assert probabilities.source == FINAL
    np.testing.assert_array_equal(np.argsort(raw), np.argsort(probabilities.values))
    assert probabilities.values.mean() == pytest.approx(labels.mean(), abs=1e-6)
    assert PlattCalibrator.from_dict(json.loads(json.dumps(calibrator.as_dict()))) == calibrator
    with pytest.raises(ValueError, match="reverse the ranking"):
        fit_calibrator(1 - raw, labels)


# ------------------------------------------------------------------------------ policy


@pytest.mark.parametrize(
    ("r", "review_from", "decline_from"),
    [(0.5, 0.020, 0.271), (0.7, 0.014, 0.380), (0.8, 0.0125, 0.475), (0.9, 0.011, 0.633), (1.0, 0.010, 0.950)],
)  # fmt: skip
def test_thresholds_match_the_approved_table(headline, r, review_from, decline_from) -> None:
    policy = policy_for(dataclasses.replace(headline, review_effectiveness=r))
    assert policy.review_from == pytest.approx(review_from, abs=5e-4)
    assert policy.decline_from == pytest.approx(decline_from, abs=5e-4)


def test_thresholds_pick_the_cheapest_action(project: Project) -> None:
    config = load_policy_config(project)
    grid = np.linspace(0, 1, 2_001)
    for name, price in itertools.product([s.name for s in config.scenarios], [0.0, 60_000.0]):
        a = Assumptions(**config.scenario_values(name))
        actions = decide(_oof(grid), policy_for(a, price))
        costs = np.column_stack(
            [
                grid * a.cost_missed_fraud,
                a.cost_review + price + grid * (1 - a.review_effectiveness) * a.cost_missed_fraud,
                (1 - grid) * a.cost_declined_legitimate,
            ]
        )
        chosen = costs[np.arange(len(grid)), actions]
        np.testing.assert_allclose(chosen, costs.min(axis=1), rtol=1e-9)


def test_a_review_that_never_pays_leaves_one_threshold(headline) -> None:
    policy = policy_for(dataclasses.replace(headline, cost_review=900_000))
    assert policy.review_from == policy.decline_from == pytest.approx(1 / 6)


def test_the_capacity_price_is_the_smallest_that_fits_and_is_optimal(headline) -> None:
    rng = np.random.default_rng(4)
    p = rng.beta(0.6, 6, 400)
    policy = fit_policy(_oof(p), headline)
    slots = int(headline.review_capacity * len(p))
    assert (decide(_oof(p), policy) == REVIEW).sum() == slots
    cheaper = policy_for(headline, policy.capacity_price - 2 * PRICE_TOLERANCE)
    assert (decide(_oof(p), cheaper) == REVIEW).sum() > slots
    # Brute force: rank by the benefit of a review and fill the slots.
    a = headline
    without = np.minimum(p * a.cost_missed_fraud, (1 - p) * a.cost_declined_legitimate)
    with_review = a.cost_review + p * (1 - a.review_effectiveness) * a.cost_missed_fraud
    best = without.sum() - np.sort(np.maximum(without - with_review, 0))[::-1][:slots].sum()
    actions = decide(_oof(p), policy)
    cost = np.where(
        actions == REVIEW,
        with_review,
        np.where(actions == DECLINE, (1 - p) * a.cost_declined_legitimate, p * a.cost_missed_fraud),
    )
    assert cost.sum() == pytest.approx(best, rel=1e-9)


def test_tied_probabilities_leave_the_review_band_together(headline) -> None:
    policy = fit_policy(_oof([0.2] * 30 + [0.001] * 70), headline)
    assert (decide(_oof([0.2] * 30), policy) != REVIEW).all()


def test_no_price_when_the_capacity_is_not_reached(headline) -> None:
    assert fit_policy(_oof([0.001] * 99 + [0.3]), headline).capacity_price == 0


def test_the_policy_refuses_anything_but_calibrated_probabilities(headline) -> None:
    with pytest.raises(TypeError, match="calibrated"):
        decide(np.array([0.1, 0.9]), policy_for(headline))
    with pytest.raises(ValueError, match="out-of-fold"):
        fit_policy(CalibratedProbabilities(np.array([0.1, 0.9]), FINAL), headline)
    with pytest.raises(ValueError, match="out-of-fold"):
        fit_policy(np.array([0.1, 0.9]), headline)


def test_outcomes_by_hand(headline) -> None:
    labels = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    actions = [APPROVE, REVIEW, REVIEW, DECLINE, APPROVE, APPROVE, APPROVE, REVIEW, DECLINE, 0]
    result = outcomes(labels, actions, headline)
    assert result["fraud_caught"] == pytest.approx((1 + 2 * 0.9) / 4)
    assert result["fraud_flagged"] == 0.75
    assert result["policy_fpr"] == pytest.approx(2 / 6)
    assert result["decline_precision"] == 0.5
    cost = result["simulated_cost"]
    assert cost["missed_fraud"] == pytest.approx(1.2 * 5_000_000)
    assert (cost["reviews"], cost["declined_legitimate"]) == (150_000, 1_000_000)
    assert result["simulated_cost_per_1000"] == pytest.approx(cost["total"] * 100)


def test_policy_round_trips_through_json(headline) -> None:
    policy = policy_for(headline, 12_345.678)
    assert Policy.from_dict(json.loads(json.dumps(policy.as_dict()))) == policy


def test_reviewing_the_top_share_never_splits_a_tie() -> None:
    assert review_top_share([0.9, 0.8, 0.1, 0.1], 0.5).tolist() == [1, 1, 0, 0]
    assert review_top_share([0.9, 0.8, 0.8, 0.1], 0.5).tolist() == [1, 0, 0, 0]
    assert review_top_share([0.9, 0.8], 0.1).tolist() == [0, 0]


# ---------------------------------------------------------------- the stage, end to end


@pytest.fixture
def decision_project(data_project: Project) -> Project:
    """A synthetic project after Stage C: a saved champion, a saved baseline, their reports."""
    project = data_project
    frame = make_applications(project.features, 6_000, seed=5)
    z = (frame["credit_risk_score"] - frame["credit_risk_score"].mean()) / frame[
        "credit_risk_score"
    ].std()
    rng = np.random.default_rng(6)
    frame["fraud_bool"] = (rng.random(len(frame)) < 1 / (1 + np.exp(3 - 1.5 * z))).astype("int64")
    frame = frame.sort_values("month", kind="stable").reset_index(drop=True)
    frame.to_parquet(project.path(project.data.dataset.processed_path), index=False)
    config = load_training_config(project)
    train = frame[frame["month"] <= 4]
    month5 = frame[frame["month"] == 5]

    def save(model_type, choice, params, name, directory):
        codes = "raw" if choice.strategy == "legacy" else "mapped"
        features, labels = model_inputs(train, project, config, missing_codes=codes)
        fitted = fit_pipeline(model_type, choice, params, features, labels, project, config, seed=1)
        metadata = build_metadata(
            fitted.pipeline,
            name=name,
            stage="test",
            choice=choice,
            params=params,
            project=project,
            config=config,
            training={"months": [0, 1, 2, 3, 4]},
            metrics={},
            latency={},
        )
        save_pipeline(project.path(directory), fitted.pipeline, metadata)
        return stage.recall_at_fpr(month5["fraud_bool"], fitted.pipeline.predict_scores(month5))

    small = {"n_estimators": 40, "max_depth": 3, "learning_rate": 0.2}
    choice = StrategyChoice("s2", class_weighting="sqrt_balanced")
    best = save("xgboost", choice, small, "xgboost/s2", stage.champion_directory("xgboost/s2"))
    trees = {"iterations": 20, "depth": 3}
    legacy = save("catboost", fixed_choice("legacy", config), trees, "nb", package.BASELINE_DIR)
    reports = {
        stage.SELECTION: {"champion": "xgboost/s2", "recall_at_fpr": {"xgboost/s2": best.recall}},
        stage.BASELINE: {
            "metrics": {"raw_score_threshold": legacy.threshold, "recall_at_fpr": legacy.recall},
            "notebook_thresholds": [{"threshold": 0.5}, {"threshold": 0.073}],
        },
    }
    for path, content in reports.items():
        project.path(path).parent.mkdir(parents=True, exist_ok=True)
        project.path(path).write_text(json.dumps(content), encoding="utf-8")
    return project


def test_the_stage_uses_month_5_only_and_the_package_freezes(
    decision_project: Project, monkeypatch, tmp_path_factory
) -> None:
    project = decision_project
    asked = []
    load = stage.load_development_frame

    def spy(project, **kwargs):
        asked.append(kwargs["months"])
        return load(project, **kwargs)

    monkeypatch.setattr(stage, "load_development_frame", spy)
    result = stage.compute_decision(str(project.root))
    assert asked == [[5]]

    report = json.loads(json.dumps(result["report"]))  # JSON-ready
    config = load_policy_config(project)
    assert set(report["scenarios"]) == {"headline", *(s.name for s in config.scenarios)}
    assert len(report["scenarios"]) == 14
    for name, row in report["scenarios"].items():
        k = config.scenario_values(name)["review_capacity"] if name != "headline" else 0.05
        assert row["review_share"] <= k
    for key, interval in report["scenarios"]["headline"]["intervals"].items():
        assert interval["low"] <= report["scenarios"]["headline"][key] <= interval["high"]
    assert report["explanations"]["global_importance"][0]["feature"] == "credit_risk_score"
    text = stage.render_decision(report)
    assert text.startswith("# Calibration") and "not independent performance" in text
    assert "simulated under stated assumptions" in text

    stage.write_package(project, result["package"])
    project.path(stage.REPORT_JSON).parent.mkdir(parents=True, exist_ok=True)
    project.path(stage.REPORT_JSON).write_text(json.dumps(report), encoding="utf-8")
    loaded = package.load_decision_package(project)
    month5 = load(project, months=[5])
    calibrated = loaded.probabilities(month5)
    share = (decide(calibrated, loaded.headline) == REVIEW).mean()
    assert share == report["scenarios"]["headline"]["in_sample_consistency_review_share"]

    from fraudguard.freeze import PROVENANCE_FILES

    for relative in PROVENANCE_FILES.values():
        path = project.root / relative
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("stand-in\n", encoding="utf-8")
    manifest = package.freeze_package(project, git_commit="a" * 40)
    roles = {entry["role"] for entry in manifest["files"]}
    assert {"champion_pipeline", "baseline_model", "decision_report", "code_policy"} <= roles
    copy = project.path(package.MANIFEST_COPY).read_bytes()
    assert copy == project.path(project.data.test_lock.manifest_path).read_bytes()

    with pytest.raises(stage.DecisionStageError, match="frozen"):
        stage.write_package(project, result["package"])
    with pytest.raises(FrozenManifestError, match="already exists"):
        package.freeze_package(project, git_commit="a" * 40)
    project.path(stage.PACKAGE_DIR / stage.POLICY_FILE).write_text("{}", encoding="utf-8")
    with pytest.raises(FrozenManifestError, match="changed after the freeze"):
        verify_manifest(project)


def test_contributions_add_up_exactly(decision_project: Project) -> None:
    from fraudguard.models.artifacts import load_pipeline

    pipeline, _ = load_pipeline(decision_project.path(stage.champion_directory("xgboost/s2")))
    frame = make_applications(decision_project.features, 300, seed=9)
    features = pipeline.features(frame)
    raw = pipeline.raw_scores(features)
    calibrator = PlattCalibrator(slope=0.8, intercept=-1.2, rows=1, fraud=1)
    explanation = explain(pipeline, calibrator, features)
    assert isinstance(explanation.contributions, pd.DataFrame)
    np.testing.assert_allclose(explanation.log_odds, calibrator.log_odds(raw), atol=1e-4)
    shares = [row["share"] for row in global_importance(explanation, features)]
    assert sum(shares) == pytest.approx(1) and shares == sorted(shares, reverse=True)


def test_a_different_champion_stops_the_stage(decision_project: Project) -> None:
    path = decision_project.path(stage.SELECTION)
    path.write_text(
        json.dumps({"champion": "xgboost/s2", "recall_at_fpr": {"xgboost/s2": 0.123}}), "utf-8"
    )
    with pytest.raises(stage.DecisionStageError, match="differs from the Stage C report"):
        stage.compute_decision(str(decision_project.root))
