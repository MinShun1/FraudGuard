"""The DVC pipeline: a training stage runs only once the owner has approved it.

Milestone M4 wired Stage A, the stability check, Stage B and Stage C into ``dvc.yaml``, all
frozen. The owner's M5 approval (2026-12-22) unfroze Stage A and the stability check. The owner
then approved Stage B past the A1.9 time checkpoint (decision 101): its command carries the
owner's shortlist and ``--owner-approved``. Stage C, the decision stage (R2) and the final
evaluation (R3) stay frozen: each ran once, by direct command, under its own gate. Each unfreezing
and each approval changes this test with it, so neither can happen by accident.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from fraudguard.__main__ import _build_parser
from fraudguard.config import Project
from fraudguard.models.orchestration import resolve_shortlist, stage_b_estimate
from fraudguard.training_config import load_training_config

ROOT = Path(__file__).resolve().parents[2]

TRAINING_STAGES = {
    "stage_a": "python -m fraudguard models stage-a",
    "stability_check": "python -m fraudguard models stability",
    "stage_b": (
        "python -m fraudguard models stage-b --shortlist gradient_boosting,xgboost --owner-approved"
    ),
    "stage_c": "python -m fraudguard models stage-c",
    "decision": "python -m fraudguard decision fit",
    "final_evaluation": "python -m fraudguard decision final",
}


def _stages() -> dict:
    return yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]


#: Unfrozen under the owner's M5 approval of 2026-12-22; Stage B approved by decision 101.
APPROVED_TO_RUN = frozenset({"stage_a", "stability_check", "stage_b"})


def test_only_approved_training_stages_are_unfrozen() -> None:
    stages = _stages()
    for name, command in TRAINING_STAGES.items():
        assert stages[name]["cmd"] == command
        frozen = stages[name].get("frozen") is True
        assert frozen is (name not in APPROVED_TO_RUN), f"{name}: frozen={frozen}"


def test_stage_b_carries_the_owners_approval_and_shortlist(project: Project) -> None:
    """Its estimate, from the committed reports, exceeds the owner's limit, so it runs only with
    the recorded approval (decisions 70 and 101). Resume flags never belong in the pipeline."""
    args = _build_parser().parse_args(_stages()["stage_b"]["cmd"].split()[3:])
    assert args.owner_approved and not args.resume
    assert not args.rerun_memory_aborted and not args.continue_after_failure
    config = load_training_config(project)
    stability = json.loads((ROOT / "reports/models/stability_check.json").read_text("utf-8"))
    shortlist, basis = resolve_shortlist(stability, args.shortlist, config.stage_a.shortlist_size)
    assert shortlist == ["gradient_boosting", "xgboost"]  # decision 92
    assert basis.startswith("the owner's choice")
    assert stage_b_estimate(project, config, shortlist)["exceeds_limit"]


def test_stage_b_declares_the_data_and_code_it_reads(project: Project) -> None:
    """Stage B always runs with ``--single-item``, so its own entry in ``dvc.lock`` must say
    which data and code it used."""
    deps = set(_stages()["stage_b"]["deps"])
    assert Path(project.data.dataset.processed_path).as_posix() in deps
    assert {"configs/data.yaml", "configs/features.yaml", "configs/training.yaml"} <= deps
    assert {f"src/fraudguard/{part}" for part in ("models", "features", "evaluation")} <= deps


def test_trained_models_stay_out_of_git() -> None:
    """Saved models are derivatives of the licensed data: DVC-cached locally, never in git."""
    outputs = [
        next(iter(out)) if isinstance(out, dict) else out for out in _stages()["stage_c"]["outs"]
    ]
    assert "artifacts/models" in outputs
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "artifacts/" in ignored
