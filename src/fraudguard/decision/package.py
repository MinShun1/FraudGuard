"""The frozen package: every file needed for the final evaluation and the application (A2.5)."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudguard.config import Project
from fraudguard.decision import stage
from fraudguard.decision.calibrator import CalibratedProbabilities, PlattCalibrator
from fraudguard.decision.policy import Policy
from fraudguard.freeze import build_manifest, verify_manifest, write_manifest
from fraudguard.models.artifacts import CATBOOST_FILE, METADATA_FILE, PIPELINE_FILE, load_pipeline
from fraudguard.models.strategies import TrainedPipeline

BASELINE_DIR = Path("artifacts/baseline/notebook_baseline")
MANIFEST_COPY = Path("reports/decision/frozen_manifest.json")  # artifacts/ is git-ignored


def _champion(project: Project) -> str:
    return json.loads(project.path(stage.SELECTION).read_text("utf-8"))["champion"]


def package_files(project: Project) -> dict[str, Path]:
    """Role -> file. The pipeline files hold the preprocessing and the model together."""
    champion = stage.champion_directory(_champion(project))
    return {
        "champion_pipeline": champion / PIPELINE_FILE,
        "champion_metadata": champion / METADATA_FILE,
        "calibrator": stage.PACKAGE_DIR / stage.CALIBRATOR_FILE,
        "policy": stage.PACKAGE_DIR / stage.POLICY_FILE,
        "scenario_table": stage.PACKAGE_DIR / stage.SCENARIO_FILE,
        "baseline_pipeline": BASELINE_DIR / PIPELINE_FILE,
        "baseline_model": BASELINE_DIR / CATBOOST_FILE,
        "baseline_metadata": BASELINE_DIR / METADATA_FILE,
        "selection_report": stage.SELECTION,
        "baseline_report": stage.BASELINE,
        "decision_report": stage.REPORT_JSON,
    }


def freeze_package(project: Project, *, git_commit: str) -> dict[str, Any]:
    """Write the manifest once, copy it to ``reports/`` and check every hash again."""
    load_decision_package(project)  # the files load and belong together
    load_pipeline(project.path(BASELINE_DIR))
    manifest = build_manifest(
        project,
        package_files(project),
        git_commit=git_commit,
        notes="Champion and notebook baseline (historical baseline with known selection "
        "leakage), frozen before months 6-7 are unlocked. No change after the final results.",
    )
    path = write_manifest(project, manifest)
    copy = project.path(MANIFEST_COPY)
    copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, copy)
    return verify_manifest(project)


@dataclass(frozen=True)
class DecisionPackage:
    """The champion with its calibrator and policies, ready to score applications."""

    pipeline: TrainedPipeline
    metadata: dict[str, Any]
    calibrator: PlattCalibrator
    policies: dict[str, Policy]  # "headline" and every scenario
    comparison_thresholds: dict[str, Any]

    @property
    def headline(self) -> Policy:
        return self.policies[stage.HEADLINE]

    def probabilities(self, frame: pd.DataFrame) -> CalibratedProbabilities:
        """Calibrated fraud probabilities for raw applications."""
        raw = np.asarray(self.pipeline.raw_scores(self.pipeline.features(frame)))
        return self.calibrator.probabilities(raw)


def load_decision_package(project: Project) -> DecisionPackage:
    """Load the champion, calibrator and policies, and check that they belong together."""

    def read(name: str) -> dict[str, Any]:
        return json.loads(project.path(stage.PACKAGE_DIR / name).read_text("utf-8"))

    champion = _champion(project)
    pipeline, metadata = load_pipeline(project.path(stage.champion_directory(champion)))
    calibrator, policy = read(stage.CALIBRATOR_FILE), read(stage.POLICY_FILE)
    if not champion == metadata["name"] == calibrator["champion"] == policy["champion"]:
        raise stage.DecisionStageError("the model, calibrator and policy are for different models")
    policies = {
        name: Policy.from_dict(values)
        for name, values in read(stage.SCENARIO_FILE)["scenarios"].items()
    }
    if policies[stage.HEADLINE] != Policy.from_dict(policy["policy"]):
        raise stage.DecisionStageError("the headline policy differs from the scenario table")
    return DecisionPackage(
        pipeline=pipeline,
        metadata=metadata,
        calibrator=PlattCalibrator.from_dict(calibrator),
        policies=policies,
        comparison_thresholds=policy["comparison_thresholds"],
    )
