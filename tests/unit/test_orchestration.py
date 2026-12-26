"""Training orchestration on synthetic data: stages, gates, memory guard, saved finalists."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fraudguard.config import ConfigError, Project
from fraudguard.evaluation.calibration import brier_score, log_loss
from fraudguard.evaluation.metrics import pr_auc, recall_at_fpr
from fraudguard.evaluation.selection import Finalist, select_champion
from fraudguard.features.sampling import write_stage_a_samples
from fraudguard.models import strategies
from fraudguard.models.artifacts import load_pipeline
from fraudguard.models.orchestration import (
    PILOT_JSON,
    RUNS_DIR,
    STAGE_A_RULE,
    ShortlistChangedError,
    StageBCheckpointError,
    fit_and_score,
    in_process_runner,
    monitored_runner,
    rank_types,
    resolve_shortlist,
    run_stability_check,
    run_stage_a,
    run_stage_b,
    run_stage_c,
)
from fraudguard.models.strategies import prior_corrected, refit_rounds
from fraudguard.models.tuning import TrialFailedError
from fraudguard.resources import MemoryBudgetError, MemoryPolicy
from fraudguard.tracking import Tracker
from fraudguard.training_config import MODEL_TYPES, TrainingConfig, load_training_config
from tests import resource_targets


@pytest.fixture
def ready(data_project: Project) -> tuple[Project, TrainingConfig]:
    """A synthetic project with the Stage A samples drawn."""
    config = load_training_config(data_project)
    write_stage_a_samples(data_project, config)
    return data_project, config


def _pilot(project: Project, hours: dict[str, float]) -> None:
    path = project.path(PILOT_JSON)
    path.parent.mkdir(parents=True, exist_ok=True)
    per_type = {name: value * 3600 for name, value in hours.items()}
    path.write_text(json.dumps({"budget": {"stage_b_per_type_seconds": per_type}}), "utf-8")


def _fixed_metrics(recalls: dict[str, float]):
    """A runner returning set metrics per model type, for the gates' logic."""
    calls: list[str] = []

    def runner(target, spec, label):
        calls.append(label)
        recall = recalls[spec["model_type"]]
        detected = round(recall * 1000)  # exact counts, as real jobs report them
        metrics = {
            "recall_at_fpr": detected / 1000,
            "detected_fraud": detected,
            "eval_fraud": 1000,
            "pr_auc": recall / 2,
        }
        if target.__name__ == "trial_job":
            return {"folds": [{"metrics": metrics, "iterations": None} for _ in range(2)]}
        return {"metrics": metrics, "iterations": None}

    return runner, calls


def test_stage_a_trains_every_type_on_both_folds(ready) -> None:
    project, config = ready
    tracker = Tracker(project)
    report = run_stage_a(project, config, runner=in_process_runner, tracker=tracker)
    assert set(report["results"]) == set(MODEL_TYPES)
    assert all(set(folds) == {"fold1", "fold2"} for folds in report["results"].values())
    assert len(report["shortlist"]) == 2 and len(report["top_k"]) == 4
    assert report["shortlist"] == report["top_k"][:2]
    log = json.loads(project.path(RUNS_DIR / "stage_a.json").read_text("utf-8"))
    assert set(log["status"].values()) == {"ok"} and len(log["planned"]) == 20
    assert project.path("reports/models/stage_a.md").is_file()
    runs = tracker.client.search_runs([tracker.experiment_id], max_results=100)
    assert len(runs) == 20


def test_a_memory_stop_halts_the_stage_and_keeps_the_job_list(ready) -> None:
    project, config = ready
    calls: list[str] = []

    def runner(target, spec, label):
        calls.append(label)
        if len(calls) == 3:
            raise MemoryBudgetError(f"{label} was stopped by the watchdog")
        return {"metrics": {"recall_at_fpr": 0.5, "pr_auc": 0.1}, "iterations": None}

    with pytest.raises(MemoryBudgetError):
        run_stage_a(project, config, runner=runner)
    log = json.loads(project.path(RUNS_DIR / "stage_a.json").read_text("utf-8"))
    statuses = list(log["status"].values())
    assert len(log["planned"]) == 20  # unchanged: nothing skipped or added
    assert statuses[:3] == ["ok", "ok", "aborted: memory"]
    assert set(statuses[3:]) == {"pending"}
    assert len(calls) == 3  # no retry with other settings


def test_the_stability_check_continues_or_stops(ready) -> None:
    project, config = ready
    stage_a = {
        "shortlist": ["lightgbm", "catboost"],
        "top_k": ["lightgbm", "catboost", "xgboost", "knn"],
    }
    _pilot(project, {"lightgbm": 3.1, "catboost": 7.4, "xgboost": 3.1, "knn": 1.2})
    same, _ = _fixed_metrics({"lightgbm": 0.6, "catboost": 0.55, "xgboost": 0.5, "knn": 0.3})
    report = run_stability_check(project, config, stage_a, runner=same)
    assert not report["shortlist_changed"]
    assert report["stage_b_estimate"]["estimate_hours"] == pytest.approx(10.5)
    assert report["stage_b_estimate"]["exceeds_limit"]  # reported before Stage B
    changed, _ = _fixed_metrics({"lightgbm": 0.6, "catboost": 0.4, "xgboost": 0.5, "knn": 0.3})
    with pytest.raises(ShortlistChangedError):
        run_stability_check(project, config, stage_a, runner=changed)
    stored = json.loads(project.path("reports/models/stability_check.json").read_text("utf-8"))
    assert stored["shortlist_changed"] and stored["action"].startswith("stop")
    assert stored["stage_b_estimate_full_data_top"]["shortlist"] == ["lightgbm", "xgboost"]


def _stability(changed: bool) -> dict[str, Any]:
    return {
        "shortlist_changed": changed,
        "stage_a_shortlist": ["lightgbm", "catboost"],
        "full_data_ranking": ["lightgbm", "xgboost", "catboost", "knn"],
    }


def test_a_changed_shortlist_opens_stage_b_only_with_the_owners_choice() -> None:
    with pytest.raises(ShortlistChangedError, match="owner decides"):
        resolve_shortlist(_stability(changed=True), None, 2)
    # Typed in any order, the types run in the order of the full-data ranking.
    shortlist, basis = resolve_shortlist(_stability(changed=True), ["xgboost", "lightgbm"], 2)
    assert shortlist == ["lightgbm", "xgboost"] and basis.startswith("the owner's choice")


def test_a_confirmed_shortlist_cannot_be_replaced() -> None:
    confirmed = (["lightgbm", "catboost"], "confirmed by the stability check")
    assert resolve_shortlist(_stability(changed=False), None, 2) == confirmed
    assert resolve_shortlist(_stability(changed=False), ["catboost", "lightgbm"], 2) == confirmed
    with pytest.raises(ConfigError, match="cannot replace"):
        resolve_shortlist(_stability(changed=False), ["lightgbm", "xgboost"], 2)


@pytest.mark.parametrize(
    "choice",
    [
        ["lightgbm"],
        ["lightgbm", "xgboost", "catboost"],
        ["lightgbm", "lightgbm"],
        ["lightgbm", "random_forest"],  # a real type, but never refit on full data
        ["lightgbm", ""],
    ],
)
def test_an_invalid_shortlist_is_refused(choice) -> None:
    with pytest.raises(ConfigError, match="2 different types among"):
        resolve_shortlist(_stability(changed=True), choice, 2)


def test_stage_b_stops_above_the_owners_time_limit(ready) -> None:
    project, config = ready
    _pilot(project, {"catboost": 7.4, "lightgbm": 3.1})
    runner, calls = _fixed_metrics({"catboost": 0.5, "lightgbm": 0.5})
    with pytest.raises(StageBCheckpointError, match=r"10\.5 h exceeds"):
        run_stage_b(
            project, config, ["catboost", "lightgbm"], runner=runner,
            shortlist_basis="the owner's choice",
        )  # fmt: skip
    assert calls == []  # nothing trained
    checkpoint = json.loads(
        project.path("reports/models/stage_b_checkpoint.json").read_text("utf-8")
    )
    assert checkpoint["exceeds_limit"] and checkpoint["estimate_hours"] == pytest.approx(10.5)
    assert checkpoint["shortlist_basis"] == "the owner's choice"
    text = project.path("reports/models/stage_b_checkpoint.md").read_text("utf-8")
    assert "catboost, lightgbm (the owner's choice)" in text


def test_stage_b_runs_after_the_owners_approval(ready) -> None:
    project, config = ready
    _pilot(project, {"catboost": 7.4, "lightgbm": 3.1})
    runner, calls = _fixed_metrics({"catboost": 0.5, "lightgbm": 0.6})
    report = run_stage_b(
        project, config, ["catboost", "lightgbm"], runner=runner, owner_approved=True,
        search_overrides={"max_trials": 2, "min_trials": 1},
    )  # fmt: skip
    assert report["checkpoint"]["owner_approved"]
    assert len(report["finalists"]) == 6 and len(calls) == 12  # 2 types x 3 strategies x 2 trials


def test_stage_b_and_c_end_to_end(ready) -> None:
    project, config = ready
    _pilot(project, {"logistic_regression": 0.1, "lightgbm": 0.2})
    tuning, stops, resume = None, 0, False
    while tuning is None and stops < 20:
        try:
            tuning = run_stage_b(
                project, config, ["logistic_regression", "lightgbm"], runner=in_process_runner,
                tracker=Tracker(project), search_overrides={"max_trials": 2, "min_trials": 1},
                resume=resume, continue_after_failure=resume,
            )  # fmt: skip
        except TrialFailedError as error:
            # The tiny synthetic months hold too few legitimate rows for S3 at 20:1. The trial
            # fails and is recorded, never run on a smaller sample, and Stage B stops until the
            # owner approves continuing (protocol A1.14), as the next attempt does here.
            assert "legitimate rows" in str(error)
            stops, resume = stops + 1, True
    assert tuning is not None
    for search in tuning["searches"].values():
        complete = [t for t in search["trials"] if t["state"] == "complete"]
        assert search["completed"] == len(complete) == 2
        assert all(len(t["fold_scores"]) == 2 for t in complete)
        failed = [t for t in search["trials"] if t["state"] != "complete"]
        for trial in failed:
            assert trial["choice"]["legitimate_per_fraud"] == 20
            assert "legitimate rows" in trial["error"]
        approved = [r["continue_after_failure"] for r in search["resumes"]]
        assert approved == [t["number"] for t in failed]  # one approval per failed trial
    s3 = [t for t in tuning["searches"]["lightgbm/s3"]["trials"] if t["state"] == "complete"]
    assert all("natural_rate" in fold for t in s3 for fold in t["details"]["folds"])
    selection = run_stage_c(project, config, tuning, runner=in_process_runner)
    assert selection["champion"] in {f["name"] for f in tuning["finalists"]}
    for name, payload in selection["finalists"].items():
        directory = project.path(Path("artifacts/models") / name.replace("/", "_"))
        _, metadata = load_pipeline(directory)
        assert metadata["preprocessing_steps"] == payload["preprocessing_steps"]
        assert metadata["latency"]["ms_per_1000_rows"] > 0
        assert metadata["training"]["months"] == [0, 1, 2, 3, 4]
    selection_md = project.path("reports/models/selection.md").read_text("utf-8")
    assert "not independent statistical inference" in selection_md
    assert "Recall difference interval" in selection_md
    for finalist in tuning["finalists"]:
        assert isinstance(finalist["trial"], int)
        if finalist["model_type"] == "lightgbm":
            directory = project.path(Path("artifacts/models") / finalist["name"].replace("/", "_"))
            _, metadata = load_pipeline(directory)
            assert metadata["params"]["n_estimators"] == refit_rounds(finalist["iterations"])
            assert selection["finalists"][finalist["name"]]["refit_rounds"] == refit_rounds(
                finalist["iterations"]
            )


def test_the_s3_correction_never_reaches_a_ranking(ready, monkeypatch) -> None:
    """A different constant inside S3's correction: identical rank metrics and tie-rule scores,
    while the probability diagnostics change (revision 5: the claim is limited to rankings)."""
    project, _ = ready
    spec = {
        "root": str(project.root),
        "model_type": "logistic_regression",
        "choice": {"strategy": "s3", "legitimate_per_fraud": 5},
        "params": {"C": 1.0, "max_iter": 2000},
        "fit_months": [0, 1, 2, 3],
        "eval_months": [4],
        "seed": 1,
        "return_scores": True,
    }
    before = fit_and_score(spec)
    original = strategies.prior_corrected
    monkeypatch.setattr(
        strategies, "prior_corrected", lambda p, log_beta: original(p, log_beta + 2.0)
    )
    after = fit_and_score(spec)
    assert after["metrics"] == before["metrics"]
    assert after["scores"] == before["scores"]
    assert after["natural_rate"]["brier_score"] != pytest.approx(
        before["natural_rate"]["brier_score"]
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


@pytest.mark.parametrize("shift", [math.log(0.05), math.log(0.2), 2.0])
def test_a_constant_log_odds_shift_leaves_rankings_and_the_tie_rule_unchanged(shift) -> None:
    """Plan, M4: Stage A/B/C rankings and every tie-rule step are unchanged by a shift."""
    labels, scores = _candidates(7)
    shifted = dict(scores) | {"b": prior_corrected(scores["b"], shift)}

    def stage_ranking(candidates: dict[str, np.ndarray]) -> list[str]:
        positives = int(labels.sum())
        folds = {
            name: {
                "fold1": {
                    "metrics": {
                        "recall_at_fpr": r,
                        "detected_fraud": round(r * positives),
                        "eval_fraud": positives,
                        "pr_auc": p,
                    }
                }
            }
            for name, values in candidates.items()
            for r, p in [(recall_at_fpr(labels, values).recall, pr_auc(labels, values))]
        }
        return [row["model_type"] for row in rank_types(folds)]

    latency = {"a": 14.0, "b": 9.0, "c": 11.0}  # so every step of the rule can be reached

    def tie_rule(candidates: dict[str, np.ndarray]):
        finalists = [
            Finalist(n, s, preprocessing_steps=3, latency_ms_per_1000_rows=latency[n])
            for n, s in candidates.items()
        ]
        return select_champion(labels, finalists, max_fpr=0.05, resamples=200, seed=3)

    assert stage_ranking(shifted) == stage_ranking(scores)
    before, after = tie_rule(scores), tie_rule(shifted)
    assert after.champion == before.champion and after.leader == before.leader
    assert after.steps == before.steps
    assert after.recall_at_fpr == before.recall_at_fpr
    assert after.recall_differences == before.recall_differences
    assert after.pr_auc == pytest.approx(before.pr_auc)
    for name, interval in before.pr_auc_differences.items():
        assert after.pr_auc_differences[name].low == pytest.approx(interval.low)
        assert after.pr_auc_differences[name].high == pytest.approx(interval.high)
    assert brier_score(labels, shifted["b"]) != pytest.approx(brier_score(labels, scores["b"]))
    assert log_loss(labels, shifted["b"]) != pytest.approx(log_loss(labels, scores["b"]))


def _two_folds(detected: tuple[int, int], pr: float) -> dict[str, Any]:
    return {
        f"fold{number}": {
            "metrics": {
                "recall_at_fpr": hit / total,
                "detected_fraud": hit,
                "eval_fraud": total,
                "pr_auc": pr,
            }
        }
        for number, (hit, total) in enumerate(zip(detected, (1000, 1200), strict=True), start=1)
    }


def test_stage_a_ties_are_exact_fractions_then_mean_pr_auc_then_type_order() -> None:
    """1/1000 + 10/1200 equals 6/1000 + 4/1200 exactly; their float means differ in the last
    bit, so a float sort would rank them by rounding noise instead of by PR-AUC."""
    assert np.mean([1 / 1000, 10 / 1200]) < np.mean([6 / 1000, 4 / 1200])
    results = {
        "b": _two_folds((6, 4), 0.10),
        "a": _two_folds((1, 10), 0.20),
        "c": _two_folds((1, 10), 0.20),  # tied with "a" on both: configured order keeps "a" first
        "d": _two_folds((2, 1), 0.90),
    }
    ranking = rank_types(results)
    assert [row["model_type"] for row in ranking] == ["a", "c", "b", "d"]
    assert [row["exact_recall_tie_with_next"] for row in ranking] == [True, True, False, False]
    assert ranking[0]["mean_recall_exact"] == "7/1500"
    assert "exact fractions" in STAGE_A_RULE


def test_the_stability_check_keeps_the_stage_a_order_on_an_exact_tie(ready) -> None:
    project, config = ready
    _pilot(project, {"lightgbm": 3.1, "catboost": 7.4, "xgboost": 3.1, "knn": 1.2})
    stage_a = {
        "shortlist": ["lightgbm", "catboost"],
        "top_k": ["lightgbm", "catboost", "xgboost", "knn"],
    }
    tied, _ = _fixed_metrics({"lightgbm": 0.5, "catboost": 0.5, "xgboost": 0.5, "knn": 0.3})
    report = run_stability_check(project, config, stage_a, runner=tied)
    assert report["full_data_ranking"] == ["lightgbm", "catboost", "xgboost", "knn"]
    assert not report["shortlist_changed"]


def test_job_resources_are_recorded_in_the_run_log(ready) -> None:
    project, config = ready
    _pilot(project, {"lightgbm": 3.1, "catboost": 7.4, "xgboost": 3.1, "knn": 1.2})
    stage_a = {
        "shortlist": ["lightgbm", "catboost"],
        "top_k": ["lightgbm", "catboost", "xgboost", "knn"],
    }
    plain, _ = _fixed_metrics({"lightgbm": 0.6, "catboost": 0.55, "xgboost": 0.5, "knn": 0.3})

    def measured(target, spec, label):
        return plain(target, spec, label) | {"resources": {"wall_seconds": 2.0, "peak_gib": 1.25}}

    run_stability_check(project, config, stage_a, runner=measured)
    log = json.loads(project.path(RUNS_DIR / "stability_check.json").read_text("utf-8"))
    assert log["details"]["knn"]["resources"] == {"wall_seconds": 2.0, "peak_gib": 1.25}


def test_the_monitored_runner_adds_measured_resources(project: Project) -> None:
    config = load_training_config(project)
    runner = monitored_runner(MemoryPolicy.from_config(config.resources))
    payload = runner(resource_targets.double, {"x": 21}, "tiny job")
    assert payload["value"] == 42
    assert set(payload["resources"]) == {"wall_seconds", "peak_gib", "budget_gib", "watchdog_gib"}
    assert 0 < payload["resources"]["peak_gib"] <= payload["resources"]["watchdog_gib"]
