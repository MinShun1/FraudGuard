"""Stage B search: suggestions, budget rules, both-fold scoring, memory stops."""

from __future__ import annotations

import json

import optuna
import pytest

from fraudguard.config import Project
from fraudguard.models.strategies import StrategyChoice
from fraudguard.models.tuning import (
    JournalTarget,
    TrialFailedError,
    TrialOutcome,
    run_search,
    suggest,
)
from fraudguard.resources import MemoryBudgetError
from fraudguard.training_config import TrainingConfig, load_training_config


@pytest.fixture(scope="module")
def config(project: Project) -> TrainingConfig:
    return load_training_config(project)


class FakeClock:
    def __init__(self, step: float) -> None:
        self.now, self.step = 0.0, step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def _score(params: dict, choice: StrategyChoice) -> TrialOutcome:
    value = 0.5 + 0.01 * (params.get("num_leaves", 0) % 7)
    return TrialOutcome(fold_scores=[value, value - 0.02], iterations=[100, 120])


def _trial(config: TrainingConfig, model_type: str, strategy: str):
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    return suggest(study.ask(), model_type, strategy, config)


def test_suggestions_follow_the_strategy(config) -> None:
    _, s1 = _trial(config, "lightgbm", "s1")
    assert s1.fraud_weight in (10, 15, 20) and s1.legitimate_per_fraud == 2
    _, s2 = _trial(config, "lightgbm", "s2")
    assert s2.class_weighting in ("none", "balanced", "sqrt_balanced")
    params, s3 = _trial(config, "lightgbm", "s3")
    assert s3.legitimate_per_fraud in (5, 10, 20)
    assert s3.fraud_weight is None and s3.class_weighting is None
    assert params["n_estimators"] == 3000 and 15 <= params["num_leaves"] <= 255
    # Types that take no weights get none.
    assert _trial(config, "knn", "s1")[1].fraud_weight is None
    assert _trial(config, "knn", "s2")[1].class_weighting == "none"
    with pytest.raises(ValueError, match="Stage B tunes"):
        _trial(config, "knn", "stage_a")


def test_the_search_stops_at_the_trial_limit(config) -> None:
    result = run_search("lightgbm", "s2", config, _score, folds=2, max_trials=4, min_trials=1)
    assert result.completed == 4 and not result.limit_extended
    assert all(len(t["fold_scores"]) == 2 for t in result.trials)
    assert result.best_score == max(t["score"] for t in result.trials)


def test_no_trial_starts_after_the_time_limit(config) -> None:
    clock = FakeClock(step=10.0)  # every clock reading advances 10 s
    result = run_search(
        "lightgbm", "s2", config, _score, folds=2, max_trials=25, min_trials=1,
        time_limit_seconds=45, clock=clock,
    )  # fmt: skip
    assert 1 <= result.completed < 25 and not result.limit_extended


def test_the_time_limit_extends_to_the_minimum_number_of_trials(config) -> None:
    result = run_search(
        "lightgbm", "s2", config, _score, folds=2, max_trials=25, min_trials=3,
        time_limit_seconds=0, clock=FakeClock(step=1.0),
    )  # fmt: skip
    assert result.completed == 3 and result.limit_extended


def test_a_trial_scored_on_one_fold_never_counts(config) -> None:
    def one_fold(params: dict, choice: StrategyChoice) -> TrialOutcome:
        return TrialOutcome(fold_scores=[0.9], iterations=[10])

    with pytest.raises(TrialFailedError, match="scored on all 2 folds"):
        run_search("lightgbm", "s2", config, one_fold, folds=2, max_trials=4, min_trials=1)


def test_a_failed_trial_is_recorded_uncounted_and_stops_the_search(config, tmp_path) -> None:
    """Protocol A1.14: the failed trial is discarded (never scored, never counted as completed)
    and no further trial starts."""
    calls = {"n": 0}

    def flaky(params: dict, choice: StrategyChoice) -> TrialOutcome:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("fold 2 crashed")
        return _score(params, choice)

    path = tmp_path / "search.jsonl"
    with pytest.raises(TrialFailedError, match="trial 1 failed"):
        run_search(
            "lightgbm", "s2", config, flaky, folds=2, max_trials=3, min_trials=1,
            journal=JournalTarget(path, {"test": True}),
        )  # fmt: skip
    assert calls["n"] == 2
    entries = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    trials = [entry["record"] for entry in entries if entry["kind"] == "trial"]
    assert [trial["state"] for trial in trials] == ["complete", "failed"]
    assert "score" not in trials[1] and trials[1]["error"] == "RuntimeError: fold 2 crashed"
    assert entries[-1]["kind"] == "trial"  # stopped, not finished: no end record


def test_a_memory_stop_ends_the_search_without_retrying(config) -> None:
    calls = {"n": 0}

    def oom(params: dict, choice: StrategyChoice) -> TrialOutcome:
        calls["n"] += 1
        if calls["n"] == 2:
            raise MemoryBudgetError("trial stopped by the watchdog")
        return _score(params, choice)

    with pytest.raises(MemoryBudgetError):
        run_search("lightgbm", "s2", config, oom, folds=2, max_trials=10, min_trials=1)
    assert calls["n"] == 2


def test_the_search_is_reproducible(config) -> None:
    first = run_search("lightgbm", "s3", config, _score, folds=2, max_trials=5, min_trials=1)
    second = run_search("lightgbm", "s3", config, _score, folds=2, max_trials=5, min_trials=1)
    assert [t["params"] for t in first.trials] == [t["params"] for t in second.trials]
    assert [t["choice"] for t in first.trials] == [t["choice"] for t in second.trials]


def _counted(detected: tuple[int, int], pr: float) -> TrialOutcome:
    counts = [(detected[0], 1000), (detected[1], 1200)]
    return TrialOutcome(
        fold_scores=[d / n for d, n in counts],
        iterations=[None, None],
        fold_counts=counts,
        fold_pr_auc=[pr, pr],
    )


def test_best_trial_ties_are_exact_fractions_then_mean_pr_auc(config) -> None:
    """6/1000 + 4/1200 equals 1/1000 + 10/1200 exactly, although the float means differ."""
    outcomes = iter([_counted((6, 4), 0.10), _counted((1, 10), 0.30), _counted((1, 10), 0.30)])
    result = run_search(
        "lightgbm", "s2", config, lambda params, choice: next(outcomes), folds=2,
        max_trials=3, min_trials=1,
    )  # fmt: skip
    assert result.trials[0]["score"] > result.trials[1]["score"]  # the floats disagree
    assert result.best_number == 1  # exact tie, higher mean PR-AUC; trial 2 ties fully, later
    assert result.trials[1]["mean_recall_exact"] == "7/1500"
