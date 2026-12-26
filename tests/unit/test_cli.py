"""End-to-end check of the CLI on a temporary project with synthetic data."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from fraudguard.__main__ import EXIT_MISSING_INPUT, EXIT_OK, EXIT_STOPPED, main
from tests.conftest import ROOT
from tests.synthetic import make_applications


@pytest.fixture
def temp_project(tmp_path: Path, monkeypatch, project) -> Path:
    shutil.copy(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    monkeypatch.setenv("FRAUDGUARD_ROOT", str(tmp_path))
    return tmp_path


def test_version_flag(capsys) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert "fraudguard" in capsys.readouterr().out


def test_missing_raw_file_exit_code(temp_project: Path, capsys) -> None:
    assert main(["data", "validate"]) == EXIT_MISSING_INPUT
    assert "1_Data/README.md" in capsys.readouterr().err


def test_validate_then_profile(temp_project: Path, project, capsys) -> None:
    frame = make_applications(project.features, n_rows=1_500, seed=3)
    config_path = temp_project / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text("utf-8"))
    config["dataset"]["expected_rows"] = len(frame)
    config["dataset"]["expected_fraud"] = int(frame["fraud_bool"].sum())
    config["dataset"]["sha256"] = None  # the pinned checksum belongs to the real Base.csv
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    raw = temp_project / "1_Data" / "raw" / "Base.csv"
    raw.parent.mkdir(parents=True)
    frame.to_csv(raw, index=False)

    assert main(["data", "validate"]) == EXIT_OK
    assert main(["data", "profile"]) == EXIT_OK
    assert (temp_project / "1_Data" / "processed" / "base_validated.parquet").is_file()
    assert (temp_project / "reports" / "data" / "data_profile.md").is_file()
    assert "Validated Base.csv" in capsys.readouterr().out


@pytest.mark.parametrize("error", ["memory", "shortlist", "tie"])
def test_training_stops_exit_with_code_3(temp_project: Path, monkeypatch, capsys, error) -> None:
    from fraudguard import provenance
    from fraudguard.evaluation.selection import UnresolvedTieError
    from fraudguard.models import orchestration
    from fraudguard.resources import MemoryBudgetError

    exception = {
        "memory": MemoryBudgetError("job stopped by the watchdog"),
        "shortlist": orchestration.ShortlistChangedError("top two changed"),
        "tie": UnresolvedTieError("exact tie"),
    }[error]

    def stop(*args, **kwargs):
        raise exception

    monkeypatch.setattr(provenance, "require_committed_code", lambda project: "0" * 40)
    monkeypatch.setattr(orchestration, "run_stage_a", stop)
    assert main(["models", "stage-a"]) == EXIT_STOPPED
    assert "stop and ask" in capsys.readouterr().err


def test_stage_b_needs_the_stability_report(temp_project: Path, monkeypatch, capsys) -> None:
    from fraudguard import provenance

    monkeypatch.setattr(provenance, "require_committed_code", lambda project: "0" * 40)
    assert main(["models", "stage-b"]) == EXIT_MISSING_INPUT
    assert "stability_check.json" in capsys.readouterr().err


def _stability_report(root: Path) -> None:
    path = root / "reports" / "models" / "stability_check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"shortlist_changed": False, "stage_a_shortlist": ["lightgbm", "catboost"]}),
        encoding="utf-8",
    )


def test_stage_b_resume_flags_reach_the_stage(temp_project: Path, monkeypatch, capsys) -> None:
    from fraudguard import provenance
    from fraudguard.models import orchestration

    _stability_report(temp_project)
    seen: dict = {}

    def fake_stage_b(project, config, shortlist, **kwargs):
        seen.update(kwargs, shortlist=shortlist)
        return {"finalists": []}

    monkeypatch.setattr(provenance, "require_committed_code", lambda project: "0" * 40)
    monkeypatch.setattr(orchestration, "run_stage_b", fake_stage_b)
    assert main(["models", "stage-b", "--resume", "--rerun-memory-aborted"]) == EXIT_OK
    assert seen["resume"] and seen["rerun_memory_aborted"] and not seen["continue_after_failure"]
    assert seen["shortlist"] == ["lightgbm", "catboost"]
    assert "continued from its journals" in capsys.readouterr().out
    assert main(["models", "stage-b", "--resume", "--continue-after-failure"]) == EXIT_OK
    assert seen["continue_after_failure"] and not seen["rerun_memory_aborted"]
    assert main(["models", "stage-b"]) == EXIT_OK
    assert not seen["resume"] and not seen["rerun_memory_aborted"]
    assert not seen["continue_after_failure"]
    # Every trial is checked against the commit the training guard verified (A1.13).
    assert isinstance(seen["code_check"], provenance.CodeGuard)
    assert seen["code_check"].commit == "0" * 40


def test_the_stage_b_command_stops_without_the_owners_approval(
    temp_project: Path, monkeypatch, capsys
) -> None:
    """The command of ``dvc.yaml`` without its approval flag (added by decision 101), on the
    committed reports: the owner's shortlist is accepted, the estimate is reported, and nothing
    trains."""
    from fraudguard import provenance
    from fraudguard.models import orchestration

    reports = temp_project / "reports" / "models"
    reports.mkdir(parents=True)
    for name in ("stability_check.json", "timing_pilot.json"):
        shutil.copy(ROOT / "reports" / "models" / name, reports / name)

    def never(*args, **kwargs):
        raise AssertionError("a search started")

    monkeypatch.setattr(provenance, "require_committed_code", lambda project: "0" * 40)
    monkeypatch.setattr(orchestration, "run_search", never)
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text("utf-8"))["stages"]
    command = stages["stage_b"]["cmd"].split()[3:]
    command.remove("--owner-approved")
    assert main(command) == EXIT_STOPPED
    output = capsys.readouterr()
    assert "gradient_boosting, xgboost (the owner's choice" in output.out
    assert "21.8 h exceeds the 8.5 h limit" in output.err
    checkpoint = json.loads((reports / "stage_b_checkpoint.json").read_text("utf-8"))
    assert checkpoint["shortlist"] == ["gradient_boosting", "xgboost"]
    assert checkpoint["exceeds_limit"] and not checkpoint["owner_approved"]
    assert not list((temp_project / "artifacts" / "runs").rglob("*.json*"))  # no journal or log


def test_stage_b_needs_a_valid_owners_choice(temp_project: Path, monkeypatch, capsys) -> None:
    from fraudguard import provenance

    reports = temp_project / "reports" / "models"
    reports.mkdir(parents=True)
    shutil.copy(ROOT / "reports/models/stability_check.json", reports / "stability_check.json")
    monkeypatch.setattr(provenance, "require_committed_code", lambda project: "0" * 40)
    assert main(["models", "stage-b"]) == EXIT_STOPPED  # the check changed it: the owner decides
    assert "--shortlist" in capsys.readouterr().err
    assert main(["models", "stage-b", "--shortlist", "xgboost"]) == EXIT_MISSING_INPUT
    assert "2 different types" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--rerun-memory-aborted", "--continue-after-failure"])
def test_an_approval_to_continue_is_only_part_of_a_resume(temp_project: Path, capsys, flag) -> None:
    assert main(["models", "stage-b", flag]) == EXIT_MISSING_INPUT
    assert f"{flag} is only valid with --resume" in capsys.readouterr().err


@pytest.mark.parametrize("stop", ["journal refusal", "code changed", "trial failed"])
def test_journal_refusals_code_changes_and_failed_trials_stop_and_ask(
    temp_project: Path, monkeypatch, capsys, stop
) -> None:
    from fraudguard import provenance
    from fraudguard.models import orchestration
    from fraudguard.models.journal import ResumeRequiredError
    from fraudguard.models.tuning import TrialFailedError

    _stability_report(temp_project)
    error = {
        "journal refusal": ResumeRequiredError("journals of an earlier Stage B run exist"),
        "code changed": provenance.CodeChangedError("the code changed during the run"),
        "trial failed": TrialFailedError("xgboost/s2: trial 4 failed (RuntimeError: boom)"),
    }[stop]

    def refuse(*args, **kwargs):
        raise error

    monkeypatch.setattr(provenance, "require_committed_code", lambda project: "0" * 40)
    monkeypatch.setattr(orchestration, "run_stage_b", refuse)
    assert main(["models", "stage-b"]) == EXIT_STOPPED
    assert "stop and ask" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["stage-a", "stability", "stage-b", "stage-c"])
def test_training_refuses_code_it_cannot_verify(temp_project: Path, capsys, command) -> None:
    """The temporary project is no git repository, so no training command may start."""
    assert main(["models", command]) == EXIT_MISSING_INPUT
    assert "cannot verify that the code is committed" in capsys.readouterr().err


def test_m2_commands_end_to_end(temp_project: Path, project, capsys) -> None:
    # Ordered by month, like the real file, so row identifiers are file positions.
    frame = make_applications(project.features, n_rows=1_500, seed=4)
    frame = frame.sort_values("month", kind="stable").reset_index(drop=True)
    config_path = temp_project / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text("utf-8"))
    config["dataset"]["expected_rows"] = len(frame)
    config["dataset"]["expected_fraud"] = int(frame["fraud_bool"].sum())
    config["dataset"]["sha256"] = None
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    raw = temp_project / "1_Data" / "raw" / "Base.csv"
    raw.parent.mkdir(parents=True)
    frame.to_csv(raw, index=False)
    assert main(["data", "validate"]) == EXIT_OK

    assert main(["features", "stage-a-sample"]) == EXIT_OK
    assert main(["data", "checks"]) == EXIT_OK
    assert main(["data", "missing-codes"]) == EXIT_OK
    assert main(["data", "velocity-check"]) == EXIT_OK
    assert main(["data", "shift"]) == EXIT_OK
    for report in (
        "reports/models/stage_a_sampling.json",
        "reports/data/feature_checks.md",
        "reports/data/missing_codes_comparison.md",
        "reports/data/velocity_check.md",
        "reports/data/month5_shift.md",
    ):
        assert (temp_project / report).is_file(), report
    assert (temp_project / "artifacts" / "samples" / "stage_a_fold2.npy").is_file()
    assert "peak" in capsys.readouterr().out
