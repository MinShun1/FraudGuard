"""The single final evaluation, rehearsed end to end on synthetic data."""

from __future__ import annotations

import json

import numpy as np
import pytest

from fraudguard.config import Project
from fraudguard.data.splits import TestSetLockedError as LockedError
from fraudguard.decision import package, stage
from fraudguard.decision.policy import REVIEW, decide
from fraudguard.evaluation import final
from fraudguard.evaluation.bootstrap import metric_interval, paired_difference
from fraudguard.evaluation.metrics import recall_at_fpr
from fraudguard.freeze import PROVENANCE_FILES, FrozenManifestError, verify_manifest
from fraudguard.reporting import write_report
from tests.unit.test_decision import decision_project  # noqa: F401  (fixture)


@pytest.fixture
def frozen_project(decision_project: Project) -> Project:  # noqa: F811
    project = decision_project
    result = stage.compute_decision(str(project.root))
    stage.write_package(project, result["package"])
    text = stage.render_decision(result["report"])
    write_report(project, result["report"], stage.REPORT_JSON, stage.REPORT_MD, text)
    for relative in PROVENANCE_FILES.values():
        path = project.root / relative
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("stand-in\n", encoding="utf-8")
    package.freeze_package(project, git_commit="a" * 40)
    return project


def _log(project: Project) -> list[str]:
    path = project.path(project.data.test_lock.access_log_path)
    return path.read_text("utf-8").splitlines() if path.exists() else []


def test_the_final_evaluation_opens_the_test_months_exactly_once(
    frozen_project: Project, monkeypatch
) -> None:
    project = frozen_project
    monkeypatch.delenv("FRAUDGUARD_UNLOCK_TEST", raising=False)
    with pytest.raises(LockedError, match="locked"):
        final.compute_final(str(project.root), "rehearsal")
    assert _log(project) == [] and not project.path(final.TABLE).exists()

    monkeypatch.setenv("FRAUDGUARD_UNLOCK_TEST", "1")
    report = final.compute_final(str(project.root), "rehearsal")
    assert len(_log(project)) == 1
    assert report["months"] == [6, 7]
    verify_manifest(project)  # nothing in the package changed

    saved = np.load(project.path(final.TABLE))
    labels, champion = saved["labels"], saved["champion"]
    assert report["rows"] == len(labels) and set(saved["months"]) == {6, 7}
    model = report["models"]["champion"]
    assert model["recall_at_fpr"] == recall_at_fpr(labels, champion, 0.05).recall
    assert model["detected_fraud"] / report["fraud"] == pytest.approx(model["recall_at_fpr"])
    fixed = model["month_5_threshold"]
    assert fixed["flagged_share"] == pytest.approx(fixed["flagged_share_identity"])
    assert sum(row["fraud"] for row in model["by_month"].values()) == report["fraud"]
    assert set(report["models"]) == {"champion", "notebook_baseline"}

    # The frozen policies are applied unchanged.
    frozen = package.load_decision_package(project)
    probabilities = frozen.calibrator.probabilities(champion)
    assert set(report["policies"]) == set(frozen.policies) and len(frozen.policies) == 14
    for name, policy in frozen.policies.items():
        row = report["policies"][name]
        assert row["review_from"] == policy.review_from
        assert row["review_share"] == (decide(probabilities, policy) == REVIEW).mean()
    for interval in model["intervals"].values():
        assert interval["low"] <= interval["high"]

    report = json.loads(json.dumps(report))  # JSON-ready
    text = final.render_final(report)
    assert "Historical baseline with known selection leakage" in text
    assert "not an equal comparison" in text and "simulated under stated assumptions" in text
    assert "only independent performance estimates" in text

    with pytest.raises(final.FinalEvaluationError, match="already been run"):
        final.compute_final(str(project.root), "again")
    assert len(_log(project)) == 1


def test_a_changed_package_never_reaches_the_test_months(
    frozen_project: Project, monkeypatch
) -> None:
    monkeypatch.setenv("FRAUDGUARD_UNLOCK_TEST", "1")
    path = frozen_project.path(stage.PACKAGE_DIR / stage.POLICY_FILE)
    path.write_text(path.read_text("utf-8").replace("0.05", "0.06"), encoding="utf-8")
    with pytest.raises(FrozenManifestError, match="changed after the freeze"):
        final.compute_final(str(frozen_project.root), "rehearsal")
    assert _log(frozen_project) == []


def test_the_shared_loop_equals_the_reference_bootstrap() -> None:
    rng = np.random.default_rng(3)
    labels = (rng.random(1_500) < 0.1).astype(int)
    scores = {
        "champion": np.round(rng.normal(labels * 1.2, 1), 2),  # rounded: ties
        "notebook_baseline": np.round(rng.normal(labels * 0.9, 1), 2),
    }
    options = {"resamples": 60, "seed": 5}
    result = final.bootstrap_models(
        labels, scores, {"champion": 1.0, "notebook_baseline": 1.0}, **options
    )
    for key, metric in final.METRICS.items():
        for name, values in scores.items():
            expected = metric_interval(labels, values, metric, **options)
            reference = pytest.approx({"low": expected.low, "high": expected.high}, rel=1e-12)
            assert result["models"][name][key] == reference
        lead = paired_difference(labels, *scores.values(), metric, **options)
        assert result["lead"][key] == pytest.approx({"low": lead.low, "high": lead.high})
